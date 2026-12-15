
import os
import copy
import shutil
import asyncio
import itertools

import numpy as np

from .runtime import Runtime
from ..types import WarehouseObject
from ..utils import LoggerManager, SpillBuffer, at_exit
from ..utils.utils import memory_limit
from ..profile import global_profiler


__all__ = ['Warehouse']


def _select(obj, select):
    return obj if select is None else select(obj)


# Broadcast large arrays by slabs (scatter from the root warehouse, then all-gather between
# node warehouses), so the root sends each array once instead of once per node.
_SCATTER_BROADCAST = os.environ.get('MOSAIC_SCATTER_BROADCAST', '1') == '1'
_SCATTER_MIN_BYTES = int(os.environ.get('MOSAIC_SCATTER_MIN_BYTES', 1024**2))


def _scatter_keys(__dict__, num_slabs):
    """Attributes worth splitting into slabs: large C-contiguous arrays with enough rows."""
    return [key for key, value in __dict__.items()
            if type(value) is np.ndarray
            and value.ndim > 0 and value.shape[0] >= num_slabs
            and value.nbytes >= _SCATTER_MIN_BYTES
            and value.flags.c_contiguous]


class Warehouse(Runtime):
    """
    A warehouse represents a key-value storage that is located in a specific runtime,
    and is accessible from all other runtimes.

    Values written into the warehouse cannot be re-assigned, are not writable.

    When a runtime pulls a value from the warehouse, it stores a local cache copy for later use.

    When the amount of memory (usually 25% of total memory) used by the warehouse is exceeded, its contents
    will spill to disk, where they can be retrieved later on.

    """

    is_warehouse = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self._warehouses = dict()
        self._spill_directory = None
        self._exec_locks = dict()
        self._scatter_count = itertools.count()
        # objects that node warehouses keep a copy of, after a scatter broadcast
        self._node_held = set()

    async def init(self, **kwargs):
        await super().init(**kwargs)

        # Set up local warehouse
        self._spill_directory = os.path.join(os.getcwd(), 'mosaic-workspace', '%s-storage' % self.uid)
        self._spill_directory.replace(':', '-')
        if not os.path.exists(self._spill_directory):
            os.makedirs(self._spill_directory)

        def _rm_dirs():
            shutil.rmtree(self._spill_directory, ignore_errors=True)

        at_exit.add(_rm_dirs)

        warehouse_memory_fraction = kwargs.pop('warehouse_memory_fraction', 0.80)
        warehouse_memory = memory_limit() * warehouse_memory_fraction

        self._local_warehouse = SpillBuffer(self._spill_directory, warehouse_memory)

    @staticmethod
    def _warehouse_uid_from_node(node):
        """Derive the warehouse UID from the node."""
        return f'warehouse:{node.uid[len("node:"):]}'

    @staticmethod
    def _node_uid_from_warehouse_uid(warehouse_uid):
        """Derive the node UID from the UID of a node warehouse."""
        return f'node:{warehouse_uid[len("warehouse:"):]}'

    def _ensure_warehouse_proxy(self, node):
        """
        Return a proxy to a warehouse, refreshing it if its UID changed.

        ``node`` is either a node, whose warehouse is used, or the UID of a node warehouse.
        Node warehouses use the UID form, because they do not hold ``_nodes``.
        The proxies are always keyed by node UID.

        """
        if isinstance(node, str):
            warehouse_uid = node
            node_uid = self._node_uid_from_warehouse_uid(warehouse_uid)
        else:
            node_uid = node.uid
            warehouse_uid = self._warehouse_uid_from_node(node)

        if (node_uid not in self._warehouses
                or self._warehouses[node_uid].uid != warehouse_uid):
            self._warehouses[node_uid] = self.proxy('warehouse', uid=warehouse_uid)
        return self._warehouses[node_uid]

    def set_logger(self):
        """
        Set up logging.

        Returns
        -------

        """
        self.logger = LoggerManager()

        if not len(self.indices) or self.mode == 'local':
            self.logger.set_local(format=self.mode)
        else:
            runtime_id = 'head' if self.mode == 'interactive' else 'monitor'
            self.logger.set_remote(runtime_id=runtime_id, format=self.mode)

    def set_profiler(self):
        """
        Set up profiling.

        Returns
        -------

        """
        global_profiler.set_remote('monitor')
        super().set_profiler()

    async def put(self, obj, uid=None, publish=False, **kwargs):
        return await self.put_remote(self.uid, obj, uid=uid, **kwargs)

    async def get(self, uid, **kwargs):
        return await self.get_remote(self.uid, uid=uid, **kwargs)

    async def drop(self, uid, **kwargs):
        return await self.drop_remote(self.uid, uid=uid, **kwargs)

    async def put_remote(self, sender_id, obj, uid=None, publish=False, **kwargs):
        """
        Put an object into the warehouse.

        Parameters
        ----------
        sender_id
        obj
        uid
        publish

        Returns
        -------

        """
        if isinstance(uid, WarehouseObject):
            uid = uid.uid

        if uid in self._local_warehouse:
            raise RuntimeError('Warehouse values are not writable')

        self._local_warehouse[uid] = obj

        if publish:
            await self.publish(sender_id, uid)

    async def get_remote(self, sender_id, uid, warehouse_id=None, node_id=None, select=None, **kwargs):
        """
        Retrieve an object from the warehouse.

        Parameters
        ----------
        sender_id
        uid
        warehouse_id
        node_id
        select : callable, optional
            Applied to the object by the warehouse that holds it, so that only the result
            is sent back (e.g. one slab of a large array). Selected results are never cached.

        Returns
        -------

        """
        if isinstance(uid, WarehouseObject):
            node_id = uid.node_id
            warehouse_id = uid.warehouse_id
            obj_id = uid.uid
        else:
            obj_id = uid

        if obj_id in self._local_warehouse:
            return _select(self._local_warehouse[obj_id], select)

        if warehouse_id == self.uid or (node_id is None and warehouse_id is None):
            retries = 0
            wait = 1
            while obj_id not in self._local_warehouse:
                await asyncio.sleep(wait)
                wait *= 1.2
                retries += 1
                if retries > 20:
                    break

            if obj_id in self._local_warehouse:
                return _select(self._local_warehouse[obj_id], select)

            raise KeyError('%s is not available in %s' % (obj_id, self.uid))

        if node_id not in self._warehouses:
            self._warehouses[node_id] = self.proxy(uid=warehouse_id)

        obj = await self._warehouses[node_id].get_remote(uid=uid, select=select, reply=True)

        if select is None and hasattr(obj, 'cached') and obj.cached:
            self._local_warehouse[obj_id] = obj

        return obj

    async def exec_remote(self, sender_id, uid, func, func_args=None, func_kwargs=None, **kwargs):
        """
        Retrieve an object from the warehouse and execute function on it.

        Parameters
        ----------
        sender_id
        uid
        func
        func_args
        func_kwargs

        Returns
        -------

        """
        if isinstance(uid, WarehouseObject):
            obj_id = uid.uid
        else:
            obj_id = uid

        # func can await (e.g. pulling its arguments from another runtime), so concurrent
        # execs on the same object must not interleave, or one would overwrite the other's result
        lock = self._exec_locks.setdefault(obj_id, asyncio.Lock())
        async with lock:
            try:
                obj = self._local_warehouse[obj_id]
            except KeyError:
                obj = None

            func_args = func_args or ()
            func_kwargs = func_kwargs or {}
            obj = await func(obj, *func_args, **func_kwargs)

            self._local_warehouse[obj_id] = obj

        warehouse_obj = WarehouseObject(obj, uid=obj_id)
        return warehouse_obj

    async def drop_remote(self, sender_id, uid, propagate=False, **kwargs):
        """
        Delete an object from the warehouse.

        Parameters
        ----------
        sender_id
        uid
        propagate

        Returns
        -------

        """
        if isinstance(uid, WarehouseObject):
            obj_id = uid.uid

            if propagate:
                node_id = uid.node_id
                warehouse_id = uid.warehouse_id

                if node_id is not None and warehouse_id is not None:
                    if node_id not in self._warehouses:
                        self._warehouses[node_id] = self.proxy(uid=warehouse_id)

                    await self._warehouses[node_id].drop_remote(uid=uid)

        else:
            obj_id = uid

        if obj_id in self._local_warehouse:
            del self._local_warehouse[obj_id]

        self._exec_locks.pop(obj_id, None)

        if obj_id in self._node_held:
            self._node_held.discard(obj_id)
            await asyncio.gather(*[self._ensure_warehouse_proxy(node).drop_remote(uid=obj_id)
                                   for node in self._nodes.values()])

    async def push_remote(self, sender_id, __dict__,
                          uid=None, warehouse_id=None, node_id=None,
                          publish=False):
        """
        Push changes into warehouse object.

        Parameters
        ----------
        sender_id
        __dict__
        uid
        warehouse_id
        node_id
        publish

        Returns
        -------

        """
        if isinstance(uid, WarehouseObject):
            node_id = uid.node_id
            warehouse_id = uid.warehouse_id
            obj_id = uid.uid
        else:
            obj_id = uid

        if obj_id in self._local_warehouse:
            obj = self._local_warehouse[obj_id]
            for key, value in __dict__.items():
                setattr(obj, key, value)

        else:
            if warehouse_id == self.uid or (node_id is None and warehouse_id is None):
                raise KeyError('%s is not available in %s' % (obj_id, self.uid))

            await self.get_remote(sender_id, uid=uid)

        if publish:
            tasks = []

            nodes = list(self._nodes.values())
            scatter_keys = _scatter_keys(__dict__, len(nodes)) \
                if _SCATTER_BROADCAST and len(nodes) > 1 else []

            if scatter_keys:
                proxies = [self._ensure_warehouse_proxy(node) for node in nodes]
                # the first time, send the nodes a copy of the object without the large arrays
                shell = None
                if obj_id not in self._node_held and obj_id in self._local_warehouse:
                    shell = self._shell(self._local_warehouse[obj_id], scatter_keys)
                tasks.append(self._scatter_push(proxies, __dict__, scatter_keys, uid, shell))
                self._node_held.add(obj_id)

            else:
                for node in nodes:
                    proxy = self._ensure_warehouse_proxy(node)
                    tasks.append(proxy.push_remote(__dict__=__dict__, uid=uid, reply=True))

            if len(self.indices):
                if 'head' not in self._warehouses:
                    self._warehouses['head'] = self.proxy('warehouse')
                tasks.append(self._warehouses['head'].push_remote(__dict__=__dict__, uid=uid, reply=True))

            await asyncio.gather(*tasks)

        elif obj_id in self._node_held:
            # the node warehouses keep a copy, so keep it up to date
            tasks = []
            for node in self._nodes.values():
                proxy = self._ensure_warehouse_proxy(node)
                tasks.append(proxy.push_remote(__dict__=__dict__, uid=uid, reply=True))

            await asyncio.gather(*tasks)

    @staticmethod
    def _shell(obj, keys):
        """Return a shallow copy of ``obj`` with the attributes in ``keys`` set to None."""
        shell = object.__new__(type(obj))
        shell.__dict__.update(obj.__dict__)
        for key in keys:
            shell.__dict__[key] = None
        return shell

    async def _scatter_push(self, proxies, __dict__, scatter_keys, uid, shell=None):
        """
        Push ``__dict__`` to the node warehouses in ``proxies``, splitting the arrays in
        ``scatter_keys`` into one slab per node along their first axis.

        1. Scatter: node k receives slab k of every array (a temporary object).
        2. All-gather: every node pulls the other slabs from the nodes that hold them,
           joins them, and updates its copy of the object.
        3. The temporary objects are dropped.

        The root sends each array once, and each node receives about one copy of it,
        whatever the number of nodes. The joined arrays are bit-identical to the originals.

        Each node warehouse keeps its copy of the object, even if the object is not cached,
        so that its workers read it from their own node instead of from the root. The root
        then forwards later pushes and drops of the object to the nodes. On the first push,
        ``shell`` is a copy of the object without the large arrays, from which the nodes
        build their copy.

        """
        num_slabs = len(proxies)
        tag = 'scatter-%s-%d' % (self.uid, next(self._scatter_count))

        slabs = [dict() for _ in range(num_slabs)]
        for key in scatter_keys:
            for index, slab in enumerate(np.array_split(__dict__[key], num_slabs, axis=0)):
                slabs[index][key] = slab

        rest = {key: value for key, value in __dict__.items() if key not in scatter_keys}
        peers = [proxy.uid for proxy in proxies]

        try:
            await asyncio.gather(*[proxy.put_remote(obj=slab, uid=tag, reply=True)
                                   for proxy, slab in zip(proxies, slabs)])

            await asyncio.gather(*[proxy.gather_push_remote(__dict__=rest, uid=uid, tag=tag,
                                                            keys=scatter_keys, peers=peers,
                                                            index=index, shell=shell, reply=True)
                                   for index, proxy in enumerate(proxies)])

        finally:
            await asyncio.gather(*[proxy.drop_remote(uid=tag) for proxy in proxies])

    async def gather_push_remote(self, sender_id, __dict__, uid, tag, keys, peers, index, shell=None):
        """
        All-gather step of a scatter broadcast (see ``_scatter_push``): join the slabs held
        by ``peers`` under ``tag`` into the arrays ``keys``, then set them on this node's copy
        of the object. Without a copy, it is built from ``shell``.

        """
        async def fetch(peer_index):
            if peer_index == index:
                return self._local_warehouse[tag]

            proxy = self._ensure_warehouse_proxy(peers[peer_index])
            return await proxy.get_remote(uid=tag, reply=True)

        parts = await asyncio.gather(*[fetch(peer_index) for peer_index in range(len(peers))])

        __dict__ = dict(__dict__)
        for key in keys:
            __dict__[key] = np.concatenate([part[key] for part in parts], axis=0)

        # keep a local copy, so this node's workers do not read the object from the root
        obj_id = uid.uid if isinstance(uid, WarehouseObject) else uid
        if obj_id not in self._local_warehouse:
            if shell is None:
                shell = await self.get_remote(sender_id, uid=uid)
            self._local_warehouse[obj_id] = shell

        obj = self._local_warehouse[obj_id]
        for key, value in __dict__.items():
            setattr(obj, key, value)

    async def pull_remote(self, sender_id, uid, warehouse_id=None, node_id=None, attr=None):
        """
        Pull changes from warehouse object.

        Parameters
        ----------
        sender_id
        uid
        warehouse_id
        node_id
        attr

        Returns
        -------

        """
        if isinstance(uid, WarehouseObject):
            node_id = uid.node_id
            warehouse_id = uid.warehouse_id
            obj_id = uid.uid
        else:
            obj_id = uid

        if obj_id in self._local_warehouse:
            obj = self._local_warehouse[obj_id]

        else:
            if warehouse_id == self.uid or (node_id is None and warehouse_id is None):
                raise KeyError('%s is not available in %s' % (obj_id, self.uid))

            if node_id not in self._warehouses:
                self._warehouses[node_id] = self.proxy(uid=warehouse_id)

            obj = await self._warehouses[node_id].get_remote(uid=uid, reply=True)

            if not hasattr(obj, 'cached') or obj.cached:
                self._local_warehouse[obj_id] = obj

        if attr is None:
            __dict__ = copy.copy(obj.__dict__)
        else:
            if not isinstance(attr, list):
                attr = [attr]

            __dict__ = dict()
            for key in attr:
                __dict__[key] = getattr(obj, key)

        try:
            del __dict__['_tessera']
        except KeyError:
            pass

        return __dict__

    async def publish(self, sender_id, uid):
        """
        Publish object to all workers.

        Parameters
        ----------
        sender_id
        uid

        Returns
        -------

        """
        if isinstance(uid, WarehouseObject):
            obj_id = uid.uid
        else:
            obj_id = uid

        if obj_id not in self._local_warehouse:
            raise KeyError('%s is not available in %s' % (obj_id, self.uid))

        obj = self._local_warehouse[obj_id]
        tasks = []

        for node in self._nodes.values():
            proxy = self._ensure_warehouse_proxy(node)
            tasks.append(proxy.put_remote(obj=obj, uid=obj_id, reply=True))

        if len(self.indices):
            if 'head' not in self._warehouses:
                self._warehouses['head'] = self.proxy('warehouse')
            tasks.append(self._warehouses['head'].put_remote(obj=obj, uid=obj_id, reply=True))

        await asyncio.gather(*tasks)

    async def init_parameter(self, sender_id, cls, uid, args, **kwargs):
        """
        Create parameter in this worker.

        Parameters
        ----------
        sender_id : str
            Caller UID.
        cls : type
            Class of the tessera.
        uid : str
            UID of the new tessera.
        args : tuple, optional
            Arguments for the initialisation of the tessera.
        kwargs : optional
            Keyword arguments for the initialisation of the tessera.

        Returns
        -------

        """
        param = cls.local_parameter(*args, uid=uid, **kwargs)
        tessera = param._tessera

        self._local_warehouse[uid] = param
        tessera.register_proxy(sender_id)

        return tessera._cls_attr_names

    async def stop(self, sender_id=None):
        await super().stop(sender_id=sender_id)
        shutil.rmtree(self._spill_directory, ignore_errors=True)
