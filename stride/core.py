
import os
import uuid
import pickle
import asyncio
import inspect
import weakref
import functools
from abc import abstractmethod
from collections import OrderedDict

import mosaic
from mosaic import types
from mosaic.core.base import CMDBase
from mosaic.core import TesseraProxy, TaskProxy


__all__ = ['Variable', 'Operator']


async def _maybe_sum(a, b):
    if isinstance(a, types.awaitable_types):
        a = await a.result()

    if isinstance(b, types.awaitable_types):
        b = await b.result()

    if b is None:
        return a

    elif a is None:
        return b

    else:
        if isinstance(a, tuple) and not isinstance(b, tuple):
            return a[0] + b, a[1]
        elif not isinstance(a, tuple) and isinstance(b, tuple):
            return b[0] + a, b[1]
        elif isinstance(a, tuple) and isinstance(b, tuple):
            return a[0] + b[0], a[1] + b[1]
        return a + b


# running totals owned by the gradient reduction (Variable.adjoint's redux), by id
_redux_owned = weakref.WeakValueDictionary()


def _redux_own(g):
    """
    Return ``g`` if the reduction already owns it, else a copy of it that it owns.
    Immutable values (None, numbers) are returned as they are.
    """
    if isinstance(g, tuple):
        return tuple(_redux_own(x) for x in g)

    if g is None or isinstance(g, (int, float, complex)):
        return g

    if _redux_owned.get(id(g)) is g:
        return g

    g = g.copy()
    _redux_owned[id(g)] = g
    return g


def _redux_iadd(a, b):
    """
    Add ``b`` into ``a`` (owned by the reduction) in place. If ``a`` had no ``grad`` or
    ``prec`` and takes ``b``'s object, that object is copied, so later in-place adds never
    write into ``b``'s.
    """
    a += b

    for attr in ('grad', 'prec'):
        b_attr = getattr(b, attr, None)
        if b_attr is not None and getattr(a, attr, None) is b_attr:
            setattr(a, attr, b_attr.copy())

    return a


async def _maybe_iadd(a, b):
    """
    ``_maybe_sum`` for the warehouse's running total ``a`` in ``Variable.adjoint``'s redux.

    The first gradient is returned as it is, as in ``_maybe_sum``. From the second on, ``a``
    is copied once (it may also be held elsewhere, e.g. stored in the warehouse under its own
    key) and every gradient is added into that copy in place, instead of copying the whole
    total for every shot. ``b`` is never modified.
    """
    if isinstance(a, types.awaitable_types):
        a = await a.result()

    if isinstance(b, types.awaitable_types):
        b = await b.result()

    if b is None:
        return a

    elif a is None:
        return b

    a = _redux_own(a)

    if isinstance(a, tuple) and not isinstance(b, tuple):
        return _redux_iadd(a[0], b), a[1]
    elif not isinstance(a, tuple) and isinstance(b, tuple):
        return _redux_iadd(a, b[0]), b[1]
    elif isinstance(a, tuple) and isinstance(b, tuple):
        return _redux_iadd(a[0], b[0]), _redux_iadd(a[1], b[1])
    return _redux_iadd(a, b)


def _serialise_grad(result):
    """
    Turn a redux closure's result into a ``{suffix: bytes}`` dict for the
    :class:`~mosaic.runtime.artifact_warehouse.ArtifactWarehouse` to upload.

    Pickles the whole gradient object (data + any prec sub-object). The
    accumulator daemon sums the unpickled objects directly via their own
    ``__iadd__``.
    """
    grad = result[0] if isinstance(result, (list, tuple)) else result
    if isinstance(grad, tuple):
        grad = grad[0]
    if grad is None:
        return {}
    return {'grad': pickle.dumps(grad)}


# Reduce-scatter of the per-warehouse partial gradients (on by default, STRIDE_REDUX_SCATTER=0 turns it off)
#
# Without it, the variable's runtime pulls the whole partial of every warehouse one after the other,
# so the time grows linearly with the number of nodes. With it, the extended grid is cut into one
# slab per warehouse along its first axis:
#
#   1. scatter: warehouse k pulls slab k of every other partial and adds it into slab k of its own
#      partial, in place. All warehouses do this at the same time, and each one receives about one
#      partial's worth of data, whatever the number of warehouses.
#   2. gather: the variable's runtime pulls the summed slab k from every warehouse k, at the same
#      time, and adds it into the matching slab of the variable's gradient (and preconditioner).
#
# Each warehouse writes only its own slab k, and other warehouses read only their slabs j != k, so
# the in-place writes never overlap a read.


def _redux_bounds(size, k, num):
    """
    Rows ``[lo, hi)`` of slab ``k`` out of ``num``, along an axis of ``size`` rows. ``size`` does
    not have to be a multiple of ``num``: the slabs cover every row exactly once and their sizes
    differ by at most one row. If ``num > size``, some slabs are empty, which is also correct.
    """
    return k * size // num, (k + 1) * size // num


def _redux_meta(partial):
    """
    Shape, dtype and prec presence of a partial's gradient, or None if the scatter cannot handle
    it (the reduction then falls back to pulling the whole partials).
    """
    if not isinstance(partial, (list, tuple)) or not len(partial):
        return None

    grad = partial[0]
    if not hasattr(grad, 'extended_data') or getattr(grad, 'compressed', False) \
            or getattr(grad, 'grad', None) is not None:
        return None

    prec = getattr(grad, 'prec', None)
    if prec is not None and (getattr(prec, 'compressed', False)
                             or prec.extended_data.shape != grad.extended_data.shape):
        return None

    return tuple(grad.extended_data.shape), str(grad.extended_data.dtype), prec is not None


def _redux_slab(k, num, partial):
    """Slab ``k`` (out of ``num``) of a partial's gradient and preconditioner."""
    grad = partial[0]
    lo, hi = _redux_bounds(grad.extended_data.shape[0], k, num)
    prec = grad.prec.extended_data[lo:hi] if grad.prec is not None else None
    return grad.extended_data[lo:hi], prec


async def _redux_get_slab(ref, k, num):
    # ask the warehouse that owns the partial: all partials share the same key
    owner = mosaic.runtime().proxy(uid=ref.warehouse_id)
    return k, await owner.get_remote(uid=ref, select=functools.partial(_redux_slab, k, num), reply=True)


async def _redux_scatter(partial, k, refs):
    """Add slab ``k`` of every other partial into slab ``k`` of this warehouse's partial."""
    # The warehouse holds the partial as a list with one entry per gradient input of the op
    # (see Variable.adjoint's redux), and exec_remote stores what this returns under the same
    # key, so the list is kept and only its first entry, the gradient, is replaced. That gradient
    # may also be held elsewhere (see _maybe_iadd), so it is copied before the in-place adds,
    # unless the reduction already owns it.
    num = len(refs)
    grad = _redux_own(partial[0])
    lo, hi = _redux_bounds(grad.extended_data.shape[0], k, num)
    grad_slab = grad.extended_data[lo:hi]
    prec_slab = grad.prec.extended_data[lo:hi] if grad.prec is not None else None

    pulls = [_redux_get_slab(ref, k, num) for i, ref in enumerate(refs) if i != k]
    for pull in asyncio.as_completed(pulls):
        _, (other_grad, other_prec) = await pull
        grad_slab += other_grad
        if prec_slab is not None:
            prec_slab += other_prec

    return [grad, *partial[1:]]


def _redux_fits(meta, grad):
    """Whether the summed slabs of partials with ``meta`` can be added straight into ``grad``."""
    shape, _, has_prec = meta
    if not hasattr(grad, 'extended_data') or tuple(grad.extended_data.shape) != shape:
        return False

    if has_prec:
        prec = getattr(grad, 'prec', None)
        if prec is None or tuple(prec.extended_data.shape) != shape:
            return False

    return True


async def _redux_scatter_gather(refs, grad):
    """
    Sum the partials in ``refs`` (one per warehouse) into ``grad``, the variable's gradient, by
    reduce-scatter and gather. Returns the references left to pull: none, or all of them if the
    partials cannot be scattered (nothing is changed then).
    """
    runtime = mosaic.runtime()

    metas = await asyncio.gather(*[
        runtime.proxy(uid=ref.warehouse_id).get_remote(uid=ref, select=_redux_meta, reply=True)
        for ref in refs
    ])
    if metas[0] is None or any(meta != metas[0] for meta in metas) or not _redux_fits(metas[0], grad):
        return refs

    await asyncio.gather(*[
        runtime.proxy(uid=ref.warehouse_id).exec_remote(uid=ref, func=_redux_scatter,
                                                        func_args=(k, refs), reply=True)
        for k, ref in enumerate(refs)
    ])

    num = len(refs)
    pulls = [_redux_get_slab(ref, k, num) for k, ref in enumerate(refs)]
    for pull in asyncio.as_completed(pulls):
        k, (slab_grad, slab_prec) = await pull
        lo, hi = _redux_bounds(grad.extended_data.shape[0], k, num)
        grad.extended_data[lo:hi] += slab_grad
        if slab_prec is not None:
            grad.prec.extended_data[lo:hi] += slab_prec

    return []


class no_grad:

    def __init__(self, *args, **kwargs):
        self.arg_flags = dict()
        self.kwarg_flags = dict()

        self._args = args
        self._kwargs = kwargs

    def __enter__(self):
        for index, variable in zip(range(len(self._args)), self._args):
            if hasattr(variable, 'needs_grad'):
                self.arg_flags[index] = variable.needs_grad
                variable.needs_grad = False

        for key, variable in self._kwargs.items():
            if hasattr(variable, 'needs_grad'):
                self.kwarg_flags[key] = variable.needs_grad
                variable.needs_grad = False

    def __exit__(self, exc_type, exc_val, exc_tb):
        for index, variable in zip(range(len(self._args)), self._args):
            if hasattr(variable, 'needs_grad'):
                variable.needs_grad = self.arg_flags[index]

        for key, variable in self._kwargs.items():
            if hasattr(variable, 'needs_grad'):
                variable.needs_grad = self.kwarg_flags[key]


class Node:
    """
    Node in the adjoint graph.

    Parameters
    ----------
    op : Operator
        Operator to which the Node refers.
    method : str
        Method within the operator that is to be executed in the adjoint pass.
    idx : int, optional
        Index, within the argument list of the adjoint method, that this node represents.
    nxt : list, optional
        Nodes to which the result of this one will be propagated to.

    """

    def __init__(self, op, method, idx=0, nxt=None):
        self.op_name = op.uname
        self.method = method
        self.idx = idx
        self.next = nxt or []

        if hasattr(op, '_tessera') or \
                (hasattr(op, 'has_tessera') and op.has_tessera and op.is_proxy):
            op = getattr(op, '_tessera')

        self.op = op if self.method != '__noop__' else None

    @property
    def name(self):
        """
        Full name of the node.

        """
        return '%s.%s' % (self.op_name, self.method)

    @property
    def name_idx(self):
        """
        Name of the node including its index.

        """
        return '%s.%s:%d' % (self.op_name, self.method, self.idx)

    def add_next(self, node):
        """
        Add node to the list of next nodes.

        Parameters
        ----------
        node : Node

        Returns
        -------

        """
        nxt = [each.name_idx for each in self.next]

        if node.name_idx not in nxt:
            self.next.append(node)

    def copy(self):
        """
        Create a copy of the node.

        Returns
        -------
        Node

        """
        node = Node(self.op, self.method, self.idx)
        node.next = [each.copy() for each in self.next]

        return node

    def __repr__(self):
        nxt = ', '.join([each.name_idx for each in self.next])
        return '<%s, next:[%s]>' % (self.name, nxt)


class Graph:
    """
    Class representing an adjoint graph.

    """

    def __init__(self):
        self.nodes = OrderedDict()

    def add(self, node):
        """
        Add node to the graph.

        Parameters
        ----------
        node : Node

        Returns
        -------

        """
        if node.name not in self.nodes:
            self.nodes[node.name] = node

        node = self.nodes[node.name]

        for nxt in node.next:
            self.add(nxt)

        return node

    @staticmethod
    def toposort(root):
        """
        Iterate over the graph in topological order, starting a the given
        root and all the way to the leaves.

        Parameters
        ----------
        root : Node

        Returns
        -------
        iterable

        """
        next_counts = dict()
        stack = [root]
        while stack:
            node = stack.pop()

            if node.name in next_counts:
                next_counts[node.name] += 1

            else:
                next_counts[node.name] = 1
                stack.extend(node.next)

        available_nodes = [root]
        while available_nodes:
            node = available_nodes.pop()

            yield node

            for nxt in node.next:
                if next_counts[nxt.name] == 1:
                    available_nodes.append(nxt)

                else:
                    next_counts[nxt.name] -= 1

    def print(self, root=None):
        """
        Print the graph.

        Parameters
        ----------
        root : Node, optional
            Root to start the printing from if topological sorting
            is wanted.

        Returns
        -------

        """
        print(self.__repr__(root))

    def __repr__(self, root=None):
        if root is None:
            nodes = self.nodes.values()
        else:
            nodes = self.toposort(root)

        nodes = ''.join(['\t* ' + str(each) + '\n' for each in nodes])
        return '<graph %s>\n%s' % (id(self), nodes)


class Variable:
    """
    Variables are the inputs and outputs of operators, and track the
    graph through which they have travelled.

    Parameters
    ----------
    name : str, optional
        Name of the varible, defaults to automatic name.
    needs_grad : bool, optional
        Whether or not the gradient wrt to this variable is
        needed, and thus whether or not the adjoint graph starting
        from this variable needs to be constructed, defaults to False.

    """

    _count = 0

    def __init__(self, *args, **kwargs):
        cls = self.__class__
        name = kwargs.pop('name', cls.__name__.lower())
        self._init_name = name

        runtime = mosaic.runtime()
        runtime = runtime.uid if runtime else 'head'

        uname = '%s:%s_%d' % (runtime,
                              cls.__name__.lower(),
                              cls._count)

        self.name = name or uname

        uid = uuid.uuid5(uuid.NAMESPACE_OID, uname).hex
        self.uname = '%s-%d-%s' % (name or cls.__name__.lower(),
                                   cls._count,
                                   uid)

        cls._count += 1

        self.grad = None
        self.prec = None
        self.transform = kwargs.pop('transform', None)

        self.step_size = None

        self.graph = Graph()
        self.prev_op = None
        self.needs_grad = kwargs.pop('needs_grad', False)

        self._redux_grads = dict()
        self._redux_task = False

    async def adjoint(self, grad=None, **kwargs):
        """
        Run the adjoint graph that has this variable as its root.

        Parameters
        ----------
        grad : optional
            Gradient seed to start the adjoint run.
        kwargs : optional
            Extra arguments to pass on through the adjoint run.

        Returns
        -------

        """
        # init grad
        grad = grad or 1.0

        # no need to run graph
        if self.prev_op is None:
            await self.__call_adjoint__(grad, **kwargs)
            self.clear_graph()
            return self

        runtime = mosaic.runtime()

        async def redux(rec_grads, *grads):
            rec_grads = (None,)*len(grads) if rec_grads is None else rec_grads
            sums = [
                _maybe_iadd(r, g) for r, g in zip(rec_grads, grads)
            ]
            return await asyncio.gather(*sums)

        def dealloc(objs):
            def _dealloc(*args):
                loop = mosaic.get_event_loop()
                for obj in objs:
                    loop.run(obj.drop)
            return _dealloc

        prev = dict()
        prev[self.prev_op.name_idx] = grad
        returns = []
        parallel_returns = []
        deallocs = []
        try:
            self_uid = mosaic.runtime().uid
        except AttributeError:
            self_uid = None
        for node in self.graph.toposort(self.prev_op):
            kwargs_ = kwargs.copy()

            if node.method == '__noop__':
                continue

            # prepare output grads
            output_names = [each for each in prev.keys() if each.startswith(node.name)]
            output_names.sort()
            output_grads = [prev[each] for each in output_names]

            # call adjoint method
            try:
                method = getattr(node.op, node.method)
                is_proxy = isinstance(node.op, TesseraProxy)
            except AttributeError:
                method = getattr(node.op.obj, node.method)
                is_proxy = isinstance(node.op.obj, TesseraProxy)

            if hasattr(node.op, 'is_parameter') and node.op.is_parameter:
                _func_kwargs = {}
                _counter = kwargs_.pop('mosaic_counter', None)
                _task_id = kwargs_.pop('mosaic_task_id', None)
                if _counter is not None:
                    _func_kwargs['mosaic_counter'] = _counter
                if _task_id is not None:
                    _func_kwargs['mosaic_task_id'] = _task_id

                redux_grad = await runtime.exec(
                    'redux-%s' % node.op.uid, redux, output_grads,
                    func_kwargs=_func_kwargs or None,
                    serialise=_serialise_grad,
                )
                ret = method((redux_grad,), **{**kwargs_, **{'eager': True, 'redux': True}})

            else:
                if is_proxy:
                    ret = method(*output_grads, **{**kwargs_, **{'eager': True}})
                else:
                    ret = method(*output_grads, **kwargs_)

            if inspect.iscoroutine(ret) or inspect.iscoroutinefunction(ret):
                ret = await ret

            if isinstance(ret, TaskProxy):
                if ret.runtime_id == self_uid:
                    ret = await ret
                else:
                    if len(deallocs):
                        ret.add_done_callback(dealloc(deallocs))

                    if (not hasattr(node.op, 'has_tessera') or not node.op.has_tessera or not node.op.is_proxy) and \
                            (not hasattr(node.op, 'is_parameter') or not node.op.is_parameter):
                        returns.append(ret)
                    else:
                        parallel_returns.append(ret)

                input_grads = ret.outputs
            else:
                if inspect.iscoroutine(ret) or inspect.iscoroutinefunction(ret):
                    ret = await ret

                input_grads = (ret,) if not isinstance(ret, tuple) else ret

            try:
                if len(input_grads) < len(node.next):
                    raise RuntimeError('Provided %d outputs for the adjoint of operator %s, '
                                       'but %d were expected' % (len(input_grads), node.op.uname, len(node.next)))
            except TypeError:
                pass

            # store gradients for future use
            deallocs = []
            for nxt_index in range(len(node.next)):
                nxt = node.next[nxt_index]
                input_grad = input_grads[nxt_index]

                if nxt.method == '__noop__':
                    continue

                if nxt.name_idx in prev:
                    input_grad = await _maybe_sum(prev[nxt.name_idx], input_grad)

                if not isinstance(input_grad, types.awaitable_types) \
                        and hasattr(nxt.op, 'runtime_id') and nxt.op.runtime_id != runtime.uid:
                    input_grad = await runtime.put(input_grad)
                    deallocs.append(input_grad)

                prev[nxt.name_idx] = input_grad

        parallel_inits = [task.init_future for task in parallel_returns]

        eager = not len(returns) or returns[-1]._eager
        if eager:
            await asyncio.gather(*(returns + parallel_inits))
        else:
            summ_returns = []
            summ_dependencies = []
            for ret in reversed(returns):
                if ret not in summ_dependencies:
                    summ_returns.append(ret)
                    for runtime_deps in ret._dependencies.values():
                        summ_dependencies += list(runtime_deps.values())

            await asyncio.gather(*(summ_returns + parallel_inits))

        self.clear_graph()

        return self

    def detach(self, *args, **kwargs):
        """
        Create a copy of the variable that is detached from the original
        graph.

        Returns
        -------
        Variable
            Detached variable.

        """
        kwargs['name'] = kwargs.pop('name', self._init_name)
        kwargs['needs_grad'] = kwargs.pop('needs_grad', self.needs_grad)
        kwargs['transform'] = kwargs.pop('transform', self.transform)

        if hasattr(self, 'has_tessera') and self.has_tessera:
            cpy = self.__class__.parameter(*args, **kwargs)
        else:
            cpy = self.__class__(*args, **kwargs)

        if self.grad is not None:
            cpy.grad = self.grad.copy()

        if self.prec is not None:
            cpy.prec = self.prec.copy()

        return cpy

    def as_parameter(self, *args, **kwargs):
        """
        Create a copy of the variable that is detached from the original
        graph and re-initialised as a parameter.

        Returns
        -------
        Variable
            Detached variable.

        """
        kwargs['name'] = kwargs.pop('name', self._init_name)
        kwargs['needs_grad'] = kwargs.pop('needs_grad', self.needs_grad)
        kwargs['transform'] = kwargs.pop('transform', self.transform)

        cpy = self.__class__.parameter(*args, **kwargs)

        if self.grad is not None:
            cpy.grad = self.grad.copy()

        if self.prec is not None:
            cpy.prec = self.prec.copy()

        return cpy

    def copy(self, *args, **kwargs):
        """
        Create a variable that shares its characteristics with this object.

        The same parameters as those given to ``__init__`` are valid here. Otherwise the
        new object will be configured to be like this one.

        Returns
        -------
        Variable
            Copied variable.

        """
        kwargs['name'] = kwargs.pop('name', self._init_name)
        kwargs['needs_grad'] = kwargs.pop('needs_grad', self.needs_grad)
        kwargs['transform'] = kwargs.pop('transform', self.transform)

        propagate_tessera = kwargs.pop('propagate_tessera', True)

        if propagate_tessera and hasattr(self, 'has_tessera') and self.has_tessera:
            return self.__class__.parameter(*args, **kwargs)
        else:
            return self.__class__(*args, **kwargs)

    def alike(self, *args, **kwargs):
        """
        Alias for a copy.

        """
        kwargs['propagate_tessera'] = kwargs.pop('propagate_tessera', False)
        return self.copy(*args, **kwargs)

    def clear_graph(self):
        """
        Clear the adjoint graph of the variable.

        Returns
        -------

        """
        self.graph = Graph()
        self.prev_op = None

    def clear_grad(self):
        """
        Clear the gradient buffer of the variable.

        Returns
        -------

        """
        raise NotImplementedError('Unimplemented Variable method clear_grad')

    def process_grad(self):
        """
        Process the gradient of the variable for its use.

        Returns
        -------
        object
            Processed gradient

        """
        raise NotImplementedError('Unimplemented Variable method process_grad')

    async def __call_adjoint__(self, grad, redux=False, **kwargs):
        """
        Adjoint operation of the variable, which accumulates the given
        gradient on the ``Variable.grad`` attribute.

        Parameters
        ----------
        grad : object
            Provided gradient

        Returns
        -------

        """
        if redux:
            if mosaic.get_artifact_warehouse() is not None:
                return

            self._redux_grads[grad[0].warehouse_id] = grad[0]

            if not self._redux_task:
                runtime = mosaic.runtime()
                runtime.register_barrier_task(self.__redux_adjoint__)
                self._redux_task = True

            return

        if grad is None or not self.needs_grad or self.grad is None:
            return

        if isinstance(grad, (list, tuple)):
            grad = grad[0]

        self.grad += grad

    async def __redux_adjoint__(self):
        """
        Reduction adjoint operation of the variable, which accumulates the given
        gradient on the ``Variable.grad`` attribute.

        Parameters
        ----------

        Returns
        -------

        """
        if not hasattr(self, '_tessera'):
            return

        tess = self._tessera
        redux_proxy = TesseraProxy(tess._cls, runtime=tess.runtime_id, uid=tess.uid)
        redux_proxy.init_future.set_result(True)
        redux_proxy.state_changed('listening')

        grads = list(self._redux_grads.values())
        if len(grads) > 2 and self.needs_grad and self.grad is not None \
                and os.environ.get('STRIDE_REDUX_SCATTER', '1') != '0':
            grads = await _redux_scatter_gather(grads, self.grad)

        inits = []
        tasks = []
        for g in grads:
            redux_task = TaskProxy(redux_proxy, '__call_adjoint__', g)
            inits.append(redux_proxy._init_task(redux_task, g))
            tasks.append(redux_task)

        await asyncio.gather(*inits)
        await asyncio.gather(*tasks)

        drops = []
        for g in self._redux_grads.values():
            drops.append(g.drop(propagate=True))
        await asyncio.gather(*drops)

        self._redux_grads = dict()
        self._redux_task = False

    def __repr__(self):
        return self.name


class Operator:
    """
    Operators represent operations that, when performed on Variables,
    construct an adjoint graph that can then be executed in an adjoint run
    to calculate necessary gradients.

    Parameters
    ----------
    name : str, optional
        Name of the varible, defaults to automatic name.

    """

    _count = 0

    def __init__(self, *args, **kwargs):
        cls = self.__class__
        name = kwargs.pop('name', None)

        runtime = mosaic.runtime()
        runtime = runtime.uid if runtime else 'head'

        uname = '%s:%s_%d' % (runtime,
                              cls.__name__.lower(),
                              cls._count)

        self.name = name or uname

        uid = uuid.uuid5(uuid.NAMESPACE_OID, uname).hex
        self.uname = '%s-%d-%s' % (name or cls.__name__.lower(),
                                   cls._count,
                                   uid)

        cls._count += 1

        self.inputs = None
        self.num_outputs = None

    @abstractmethod
    async def forward(self, *args, **kwargs):
        """
        Method defining the forward behaviour of the operator. This
        method needs to be defined by classes inheriting from the operator.

        The method can take multiple inputs and produce multiple outputs.
        Outputs of this method should be of type Variable.

        Positional and keyword arguments to forward are processed so that
        present variables are tracked.

        This method should not be called directly from user code.

        Parameters
        ----------
        args
        kwargs

        Returns
        -------

        """
        pass

    @abstractmethod
    async def adjoint(self, *args, **kwargs):
        """
        Method defining the adjoint behaviour of the operator. This
        method needs to be defined by classes inheriting from the operator.

        The method will be called with positional arguments comprised of:
        the gradients of every output of the forward operation, followed by
        the arguments originally given when calling the forward method.

        The adjoint method needs to return a gradient for each of its
        Variable inputs (or None if the variable does not ``needs_grad``).

        This method should not be called directly from user code.

        Parameters
        ----------
        args
        kwargs

        Returns
        -------

        """
        pass

    async def __call__(self, *args, **kwargs):
        """
        Operators are executed by calling them. The operator will then
        take care of tracking all necessary Variables.

        Parameters
        ----------
        args
        kwargs

        Returns
        -------

        """
        # process inputs
        needs_grad = False

        next_ops = []

        args, kwargs = await self._process_inputs(*args, **kwargs)

        for arg in args:
            if hasattr(arg, 'needs_grad') and not isinstance(arg, CMDBase):
                needs_grad |= arg.needs_grad

                if arg.needs_grad and arg.prev_op is None:
                    next_ops.append(Node(arg, '__call_adjoint__', 0))
                elif arg.needs_grad:
                    next_ops.append(arg.prev_op)
                else:
                    next_ops.append(Node(arg, '__noop__', 0))

        # for arg in kwargs.values():
        #     if hasattr(arg, 'needs_grad') and not isinstance(arg, CMDBase):
        #         needs_grad |= arg.needs_grad
        #
        #         if arg.needs_grad and arg.prev_op is None:
        #             next_ops.append(Node(arg, '__call_adjoint__', 0))
        #         elif arg.needs_grad:
        #             next_ops.append(arg.prev_op)
        #         else:
        #             next_ops.append(Node(arg, '__noop__', 0))

        self.inputs = (args, kwargs)

        # call forward
        if inspect.iscoroutinefunction(self.forward):
            outputs = await self.forward(*args, **kwargs)
        else:
            outputs = self.forward(*args, **kwargs)
        outputs = (outputs,) if not isinstance(outputs, tuple) else outputs

        # process outputs
        for idx, output in zip(range(len(outputs)), outputs):
            if needs_grad:
                prev_op = Node(self, '__call_adjoint__', idx, next_ops)

                output.graph.add(prev_op)
                output.prev_op = prev_op

            output.needs_grad = needs_grad

        self.num_outputs = len(outputs)
        outputs = outputs if len(outputs) > 1 else outputs[0]

        return outputs

    async def __call_adjoint__(self, *output_grads, **kwargs):
        """
        This method runs the necessary operations to execute the adjoint
        of the operator.

        Parameters
        ----------
        output_grads
        kwargs

        Returns
        -------

        """
        # process inputs
        output_grads, kwargs = await self._process_inputs(*output_grads, **kwargs)

        # call adjoint
        input_args = self.inputs[0]
        input_kwargs = {**self.inputs[1], **kwargs}

        if inspect.iscoroutinefunction(self.adjoint):
            input_grads = await self.adjoint(*output_grads, *input_args, **input_kwargs)
        else:
            input_grads = self.adjoint(*output_grads, *input_args, **input_kwargs)

        # clean up
        self.inputs = None
        self.num_outputs = None

        return input_grads

    async def _process_inputs(self, *args, **kwargs):
        processed_args = []
        processed_kwargs = dict()

        for arg in args:
            if type(arg) in types.awaitable_types:
                await arg

                if isinstance(arg, types.awaitable_types):
                    continue

                arg = await arg.result()

            processed_args.append(arg)

        for key, arg in kwargs.items():
            if type(arg) in types.awaitable_types:
                await arg

                if isinstance(arg, types.awaitable_types):
                    continue

                arg = await arg.result()

            processed_kwargs[key] = arg

        return processed_args, processed_kwargs

    def __repr__(self):
        return self.name
