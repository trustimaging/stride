
import os
import tempfile
import functools
import numpy as np
from cached_property import cached_property

import mosaic
import mosaic.types
from mosaic.file_manipulation import h5

from .data import Traces, DiskTraces, ArtifactTraces
from .base import ProblemBase
from .. import plotting


__all__ = ['Shot', 'Sequence', 'Acquisitions']


def _select_slice(selection, init_ids,
                  start=None, end=None, num=None, every=1, randomly=False):

    if not len(selection):
        sel_slice = slice(start or 0, end)
        item_ids = init_ids
        item_ids.sort()
        item_ids = item_ids[sel_slice]

        if randomly is True:
            selection = np.random.permutation(item_ids).tolist()

        else:
            num_groups = int(np.ceil(len(item_ids) / num))

            selection = []

            for group_index in range(num_groups):

                group = []
                num_remaining = len(item_ids)

                start_index = group_index if every > 1 else 0
                for index in range(start_index, num_remaining, every):
                    group.append(item_ids[index])

                    if len(group) == num or not len(item_ids):
                        break

                selection += group
                item_ids = item_ids if every > 1 else list(set(item_ids) - set(group))

    next_slice = selection[:num]
    selection = selection[num:]

    next_slice.sort()

    return next_slice, selection


class Shot(ProblemBase):
    """
    A Shot is an even in which one or more transducers act as sources with a given wavelet and one or more
    transducers act as receivers and record some observed data.

    Therefore a shot object maintains data about the ids of the transducer locations that will act as sources,
    the ids of the transducer locations that will act as receivers, as well as the wavelets that will be fired and
    the observed data that is recorded.

    Parameters
    ----------
    id : int
        Identifier assigned to this shot.
    name : str
        Optional name for the shot.
    problem : Problem
        Problem to which the Shot belongs.
    geometry : Geometry
        Geometry referenced by the source/receiver transducer locations of the shot.
    sources : list
        Sources with which to initialise the shot, defaults to empty.
    receivers : list
        Receivers with which to initialise the shot, defaults to empty.
    delays : ndarray, optional
        Array of delays (in seconds) for each source in the shot.
    grid : Grid or any of Space or Time
        Grid on which the Acquisitions is defined

    """

    def __init__(self, id, name=None, problem=None, **kwargs):
        name = name or 'shot_%05d' % id
        super().__init__(name=name, problem=problem, **kwargs)

        if id < 0:
            raise ValueError('The shot needs a positive ID')

        self.id = id
        self.frame = -1
        self.acq = -1
        self.sequence_id = None

        if problem is not None:
            geometry = problem.geometry
        else:
            geometry = kwargs.pop('geometry', None)

        self._geometry = geometry
        self._acquisitions = None
        self._sequence = None

        self._source_ids = []
        self._receiver_ids = []
        self.wavelets = None
        self.observed = None

        sources = kwargs.pop('sources', None)
        receivers = kwargs.pop('receivers', None)
        delays = kwargs.pop('delays', None)
        compressed = kwargs.pop('compressed', False)

        if sources is not None and receivers is not None:
            for source in sources:
                self._source_ids.append(source.id)

            for receiver in receivers:
                self._receiver_ids.append(receiver.id)

            self.wavelets = self._traces(name='wavelets', transducer_ids=self.source_ids,
                                         grid=self.grid)
            self.observed = self._traces(name='observed', transducer_ids=self.receiver_ids,
                                         compressed=compressed,
                                         grid=self.grid)
            self.delays = self._traces(name='delays', transducer_ids=self.source_ids, shape=(len(sources), 1),
                                       grid=self.grid)

            if delays is not None:
                self.delays.data[:, 0] = delays

    @property
    def geometry(self):
        return self._geometry

    @property
    def source_ids(self):
        """
        Get ids of sources in this Shot in a list.

        """
        return self._source_ids

    @property
    def receiver_ids(self):
        """
        Get ids of receivers in this Shot in a list.

        """
        return self._receiver_ids

    @cached_property
    def sources(self):
        """
        Get sources in this Shot as a list.

        """
        locations = []
        for loc_id in self.source_ids:
            try:
                loc = self._geometry.get(loc_id)
            except AttributeError:
                return None
            locations.append(loc)

        return locations

    @cached_property
    def receivers(self):
        """
        Get receivers in this Shot as a list.

        """
        locations = []
        for loc_id in self.receiver_ids:
            try:
                loc = self._geometry.get(loc_id)
            except AttributeError:
                return None
            locations.append(loc)

        return locations

    @property
    def slow_time_index(self):
        """
        Point along the slow time.

        """
        if self.frame < 0:
            raise RuntimeError('Shot %d does not have an assigned frame.' % self.id)

        return self.frame * self.slow_time.num_acq + self.acq

    @cached_property
    def delayed_wavelets(self):
        """
        Get wavelets with delays applied to them.

        """
        if not self.delays.allocated:
            return self.wavelets

        delays = np.round(self.delays.data[:, 0] / self.time.step).astype(int)
        wavelets = self.wavelets.data.copy()

        for source_idx in range(self.num_sources):
            delay = delays[source_idx]

            if delay <= 0:
                continue

            wavelet = wavelets[source_idx, :self.time.num - delay]
            wavelet = np.pad(wavelet, ((delay, 0),),
                             mode='constant', constant_values=0)

            wavelets[source_idx, :] = wavelet

        delayed_wavelets = self.wavelets.alike(name='wavelets')
        delayed_wavelets.data[:] = wavelets

        return delayed_wavelets

    @property
    def num_sources(self):
        """
        Get number of sources in the Shot.

        """
        return len(self.source_ids)

    @property
    def num_points_sources(self):
        """
        Get total number of point sources in the Shot.

        """
        return len(self.source_ids)

    @property
    def num_receivers(self):
        """
        Get number of receivers in the Shot.

        """
        return len(self.receiver_ids)

    @property
    def num_points_receivers(self):
        """
        Get total number of point receivers in the Shot.

        """
        return len(self.receiver_ids)

    @property
    def source_coordinates(self):
        """
        Get the coordinates of all sources packed in an array format.

        Coordinates are defined as a 2 or 3-dimensional array with shape (n_sources, n_dimensions).

        """
        coordinates = np.zeros((self.num_sources, self.space.dim), dtype=np.float32)
        source_index = 0
        for source in self.sources:
            coordinates[source_index, :] = source.coordinates
            source_index += 1

        return coordinates

    @property
    def receiver_coordinates(self):
        """
        Get the coordinates of all receivers packed in an array format.

        Coordinates are defined as a 2 or 3-dimensional array with shape (n_receivers, n_dimensions).

        """
        coordinates = np.zeros((self.num_receivers, self.space.dim), dtype=np.float32)
        receiver_index = 0
        for receiver in self.receivers:
            coordinates[receiver_index, :] = receiver.coordinates
            receiver_index += 1

        return coordinates

    def sub_problem(self, shot, sub_problem):
        """
        Create a subset object for a certain shot.

        A SubProblem contains everything that is needed to fully determine how to run a particular shot.
        This method takes care of generating a new Shot object that is linked to this new SubProblem.

        Parameters
        ----------
        shot : Shot
            Shot for which the SubProblem is being generated.
        sub_problem : SubProblem
            Container for the sub-problem being generated.

        Returns
        -------
        Shot
            Newly created Shot instance.

        """
        shot = Shot(self.id,
                    name=self.name, problem=sub_problem,
                    grid=self.grid, geometry=sub_problem.geometry)

        for source_id in self.source_ids:
            shot._source_ids.append(source_id)

        for receiver_id in self.receiver_ids:
            shot._receiver_ids.append(receiver_id)

        if self.wavelets is not None:
            shot.wavelets = self.wavelets

        if self.observed is not None:
            if self.observed.compressed:
                shot.observed = self.observed.copy(compressed=False)
            else:
                shot.observed = self.observed

        if self.delays is not None:
            shot.delays = self.delays

        shot.frame = self.frame
        shot.acq = self.acq
        shot.sequence_id = self.sequence_id

        return shot

    def deallocate(self):
        """
        Deallocate memory associated with shot.

        Returns
        -------

        """
        if self.wavelets is not None:
            self.wavelets.deallocate()

        if self.observed is not None:
            self.observed.deallocate()

        if self.delays is not None:
            self.delays.deallocate()

    def plot(self, **kwargs):
        """
        Plot wavelets and observed for this shot if they are allocated.

        Parameters
        ----------
        kwargs
            Arguments for plotting.

        Returns
        -------
        axes
            Axes on which the plotting is done.

        """
        axes = []

        if self.wavelets is not None and self.wavelets.allocated:
            axes.append(self.wavelets.plot(**kwargs))

        if self.observed is not None and self.observed.allocated:
            axes.append(self.observed.plot(**kwargs))

        return axes

    def plot_wavelets(self, **kwargs):
        """
        Plot wavelets for this shot if they are allocated.

        Parameters
        ----------
        kwargs
            Arguments for plotting.

        Returns
        -------
        axes
            Axes on which the plotting is done.

        """
        if self.wavelets is not None and self.wavelets.allocated:
            return self.delayed_wavelets.plot(**kwargs)

    def plot_observed(self, **kwargs):
        """
        Plot observed for this shot if they are allocated.

        Parameters
        ----------
        kwargs
            Arguments for plotting.

        Returns
        -------
        axes
            Axes on which the plotting is done.

        """
        if self.observed is not None and self.observed.allocated:
            return self.observed.plot(**kwargs)

    def append_observed(self, *args, **kwargs):
        """
        Append the shot to the corresponding Acquisitions file.

        See :class:`~mosaic.file_manipulation.h5.HDF5` for more information on the parameters of this method.

        Returns
        -------

        """
        kwargs['parameter'] = 'acquisitions'
        kwargs['version'] = kwargs.get('version', 0)

        if h5.file_exists(*args, **kwargs):
            description = {
                'shots': {
                    str(self.id): self.__get_desc__(**kwargs)
                }
            }

            with h5.HDF5(*args, **kwargs, mode='a') as file:
                file.append(description)

        else:
            self._acquisitions.dump(*args, shot_ids=[self.id], **kwargs)

    def _traces(self, *args, **kwargs):
        h5_key = kwargs.pop('h5_key', None)
        if h5_key is not None:
            return ArtifactTraces(*args, **kwargs,
                                  h5_path=f'shots/{self.id}',
                                  h5_key=h5_key)
        if kwargs.pop('lazy_loading', False):
            return DiskTraces(*args, **kwargs,
                              path='/shots/%d/%s' % (self.id, kwargs.get('name')))
        return Traces(*args, **kwargs)

    def __get_desc__(self, **kwargs):
        description = {
            'id': self.id,
            'num_sources': self.num_sources,
            'num_receivers': self.num_receivers,
            'source_ids': self.source_ids,
            'receiver_ids': self.receiver_ids,
        }

        if self.wavelets is not None and self.wavelets.allocated:
            description['wavelets'] = self.wavelets.__get_desc__()

        if self.observed is not None and self.observed.allocated:
            description['observed'] = self.observed.__get_desc__()

        if self.delays is not None and self.delays.allocated:
            description['delays'] = self.delays.__get_desc__()

        return description

    def __set_desc__(self, description, **kwargs):
        try:
            del self.__dict__['sources']
        except:
            pass
        try:
            del self.__dict__['receivers']
        except:
            pass

        compressed = kwargs.pop('compressed', False)

        self.id = description.id

        self._source_ids = []
        for source_id in description.source_ids:
            self._source_ids.append(source_id)

        self._receiver_ids = []
        for receiver_id in description.receiver_ids:
            self._receiver_ids.append(receiver_id)

        lazy_loading = kwargs.pop('lazy_loading', False)
        h5_key = kwargs.pop('h5_key', None)

        self.wavelets = self._traces(
            name='wavelets', transducer_ids=self.source_ids,
            grid=self.grid,
            lazy_loading=lazy_loading, filename=kwargs.get('filename', None),
            h5_key=h5_key,
        )
        if not lazy_loading and 'wavelets' in description:
            self.wavelets.__set_desc__(description.wavelets, **kwargs)

        self.observed = self._traces(
            name='observed', transducer_ids=self.receiver_ids,
            compressed=compressed, grid=self.grid,
            lazy_loading=lazy_loading, filename=kwargs.get('filename', None),
            h5_key=h5_key,
        )
        if not lazy_loading and 'observed' in description:
            self.observed.__set_desc__(description.observed, **kwargs)

        self.delays = self._traces(
            name='delays', transducer_ids=self.source_ids,
            shape=(len(self.source_ids), 1), grid=self.grid,
            lazy_loading=lazy_loading, filename=kwargs.get('filename', None),
            h5_key=h5_key,
        )
        if not lazy_loading and 'delays' in description:
            self.delays.__set_desc__(description.delays, **kwargs)


class Sequence(ProblemBase):
    """
    A Sequence represents a set of shots that are fired at different times, defined
    with respect to a slow time axis.

    Parameters
    ----------
    id : int
        Identifier assigned to this sequence.
    acq : int, optional
        Acquisition number at which the sequence starts, defaults to 0.
    name : str
        Optional name for the sequence.
    problem : Problem
        Problem to which the Sequence belongs.
    geometry : Geometry
        Geometry referenced by the source/receiver transducer locations of the shots.
    acquisitions : Acquisitions
        Acquisitions to which the sequence belongs.
    grid : Grid or any of Space or Time
        Grid on which the Acquisitions is defined

    """

    def __init__(self, id, acq=0, name=None, problem=None, **kwargs):
        name = name or 'sequence_%05d' % id
        super().__init__(name=name, problem=problem, **kwargs)

        if id < 0:
            raise ValueError('The shot needs a positive ID')

        self.id = id
        self.acq = acq

        if problem is not None:
            geometry = problem.geometry
        else:
            geometry = kwargs.pop('geometry', None)

        if problem is not None:
            acquisitions = problem.acquisitions
        else:
            acquisitions = kwargs.pop('acquisitions', None)

        self._geometry = geometry
        self._acquisitions = acquisitions
        self._shots = dict()
        self._shot_selection = []

    @property
    def shots(self):
        """
        Get all shots in the Sequence as a list.

        """
        return list(self._shots.values())

    @property
    def shot_ids(self):
        """
        Get all shot IDs in the Sequence as a list.

        """
        return [each.id for each in self._shots.values()]

    @property
    def shot_starts(self):
        """
        Get all starts of shots in the Sequence as a list.

        """
        return list(self._shots.keys())

    @property
    def num_shots(self):
        """
        Get number of shots in the Sequence.

        """
        return len(self.shot_starts)

    def add(self, frame, item):
        """
        Add a new shot to the Sequence.

        Parameters
        ----------
        frame : int
            Frame number where the shot is fired.
        item : Shot
            Shot to be added to the Sequence.

        Returns
        -------

        """
        if frame in self._shots.keys():
            raise ValueError('Shot with ID "%d" starting in frame "%d" '
                             'already exists in the Sequence' % (item.id, frame))

        self._shots[frame] = item
        item._sequence = self
        item.frame = frame
        item.acq = self.acq
        item.sequence_id = self.id

    def get(self, frame):
        """
        Get a shot from the Acquisitions with a known frame.

        Parameters
        ----------
        frame : int
            Frame number of the shot in the Sequence.

        Returns
        -------
        Shot
            Found Shot.

        """
        try:
            return self._shots[frame]
        except KeyError:
            if isinstance(frame, (np.int32, np.int64)):
                return self.get(int(frame))
            raise ValueError('Shot frames have to be positive integer numbers')

    def set(self, frame, item):
        """
        Change an existing shot in the Sequence.

        Parameters
        ----------
        frame : int
            Frame number of the shot in the Sequence.
        item : Shot
            Shot to be modified in the Acquisitions.

        Returns
        -------

        """
        if frame not in self._shots.keys():
            raise ValueError('Shot with ID "%d" starting in frame "%d" '
                             'does not exists in the Sequence' % (item.id, frame))

        self._shots[frame] = item

    def select_shot_ids(self, shot_ids=None, start=None, end=None, num=None, every=1, randomly=False):
        """
        Select a number of shots according to the rules given in the arguments to the method.

        For every call to this method a new group of shots will be selected according to
        those rules until all shots have been selected. At that point, the selection will
        start again.

        Parameters
        ----------
        shot_ids : list, optional
            List of shot IDs to select from.
        start : int, optional
            Start of the slice, defaults to the first time step.
        end : int, optional
            End of the slice, defaults to the last time step.
        num : int, optional
            Number of shots to select every time the method is called.
        every : int, optional
            How many shots to skip in the selection, defaults to 1, which means taking all shots
            subsequently.
        randomly : bool, optional
            Whether to select the shots at random at in order, defaults to False.

        Returns
        -------
        list
            List with selected shots.

        """
        shot_starts = self.shot_starts if shot_ids is None else shot_ids
        next_slice, selection = _select_slice(self._shot_selection, shot_starts,
                                              start=start, end=end, num=num, every=every,
                                              randomly=randomly)
        self._shot_selection = selection

        return next_slice

    def __get_desc__(self, **kwargs):
        description = {
            'id': self.id,
            'acq': self.acq,
            'num_shots': self.num_shots,
            'shots': [],
        }

        for frame, shot in self._shots.items():
            description['shots'].append({
                'frame': frame,
                'id': shot.id
            })

        return description

    def __set_desc__(self, description, **kwargs):
        self.id = description.id
        self.acq = description.acq

        for shot_desc in description.shots:
            if shot_desc.frame not in self._shots:
                shot = self._acquisitions.get(shot_desc.id)
                self.add(shot_desc.frame, shot)


class Acquisitions(ProblemBase):
    """
    Acquisitions establish a series of shots that will be or have been fired to generate data.

    A shot is an even in which one or more transducer locations act as sources with a given wavelet and one or more
    transducer locations act as receivers and record some observed data.

    Shots are identified through a numerical ID, which is >= 0.

    Shots can be added through ``Acquisitions.add(shot)`` and can be accessed through
    ``Acquisitions.get(shot_id)``.

    The Acquisitions also provides utilities for loading and dumping these shots and their data.

    Parameters
    ----------
    name : str
        Alternative name to give to the medium.
    problem : Problem
        Problem to which the Acquisitions belongs.
    geometry : Geometry
        Geometry referenced by the source/receiver transducer locations of the shot.
    grid : Grid or any of Space or Time
        Grid on which the Acquisitions is defined

    """

    def __init__(self, name='acquisitions', problem=None, **kwargs):
        super().__init__(name=name, problem=problem, **kwargs)

        if problem is not None:
            geometry = problem.geometry
        else:
            geometry = kwargs.pop('geometry', None)

        self._geometry = geometry
        self._shots = dict()
        self._sequences = dict()
        self._shot_selection = []
        self._sequence_selection = []
        self._prev_load = None, None

    @property
    def shots(self):
        """
        Get all shots in the Acquisitions as a list.

        """
        return list(self._shots.values())

    @property
    def sequences(self):
        """
        Get all sequences in the Acquisitions as a list.

        """
        return list(self._sequences.values())

    @property
    def shot_ids(self):
        """
        Get all IDs of shots in the Acquisitions as a list.

        """
        return sorted(list(self._shots.keys()))

    @property
    def sequence_ids(self):
        """
        Get all IDs of sequences in the Acquisitions as a list.

        """
        return list(self._sequences.keys())

    @property
    def num_shots(self):
        """
        Get number of shots in the Acquisitions.

        """
        return len(self.shot_ids)

    @property
    def num_sequences(self):
        """
        Get number of sequences in the Acquisitions.

        """
        return len(self.sequence_ids)

    @property
    def num_sources_per_shot(self):
        """
        Get maximum number of sources in any shot.

        """
        num_transducers = max(*[each.num_sources for each in self._shots.values()])
        return num_transducers

    @property
    def num_receivers_per_shot(self):
        """
        Get maximum number of receivers in any shot.

        """
        num_transducers = max(*[each.num_receivers for each in self._shots.values()])
        return num_transducers

    @property
    def remaining_shots(self):
        """
        Get dict of all shots that have no observed allocated.

        """
        shots = dict()
        for shot_id, shot in self._shots.items():
            if not shot.observed.allocated:
                shots[shot_id] = shot

        return shots

    @property
    def remaining_shot_ids(self):
        """
        Get list of all shot IDs that have no observed allocated.

        """
        shot_ids = []
        for shot_id, shot in self._shots.items():
            if not shot.observed.allocated:
                shot_ids.append(shot_id)

        return shot_ids

    def add(self, item):
        """
        Add a new shot to the Acquisitions.

        Parameters
        ----------
        item : Shot
            Shot to be added to the Acquisitions.

        Returns
        -------

        """
        if item.id in self._shots.keys():
            raise ValueError('Shot with ID "%d" already exists in the Acquisitions' % item.id)

        self._shots[item.id] = item
        item._acquisitions = self

    def add_sequence(self, item):
        """
        Add a new sequence to the Acquisitions.

        Parameters
        ----------
        item : Sequence
            Sequence to be added to the Acquisitions.

        Returns
        -------

        """
        if item.id in self._sequences.keys():
            raise ValueError('Sequence with ID "%d" already exists in the Acquisitions' % item.id)

        self._sequences[item.id] = item
        item._acquisitions = self

    def get(self, id):
        """
        Get a shot from the Acquisitions with a known id.

        Parameters
        ----------
        id : int
            Identifier of the shot.

        Returns
        -------
        Shot
            Found Shot.

        """
        try:
            return self._shots[id]
        except KeyError:
            if isinstance(id, (np.int32, np.int64)):
                return self.get(int(id))
            raise ValueError('Shot IDs have to be positive integer numbers')

    def get_sequence(self, id):
        """
        Get a sequence from the Acquisitions with a known id.

        Parameters
        ----------
        id : int
            Identifier of the shot.

        Returns
        -------
        Sequence
            Found Sequence.

        """
        try:
            return self._sequences[id]
        except KeyError:
            if isinstance(id, (np.int32, np.int64)):
                return self.get(int(id))
            raise ValueError('Sequence IDs have to be positive integer numbers')

    def set(self, item):
        """
        Change an existing shot in the Acquisitions.

        Parameters
        ----------
        item : Shot
            Shot to be modified in the Acquisitions.

        Returns
        -------

        """
        if item.id not in self._shots.keys():
            raise ValueError('Shot with ID "%d" does not exist in the Acquisitions' % item.id)

        self._shots[item.id] = item

    def set_sequence(self, item):
        """
        Change an existing sequence in the Acquisitions.

        Parameters
        ----------
        item : Sequence
            Sequence to be modified in the Acquisitions.

        Returns
        -------

        """
        if item.id not in self._sequences.keys():
            raise ValueError('Sequence with ID "%d" does not exist in the Acquisitions' % item.id)

        self._sequences[item.id] = item

    def reset_selection(self):
        """
        Reset the shot and sequence selection.

        Returns
        -------

        """
        self._shot_selection = []
        self._sequence_selection = []

    def select_shot_ids(self, shot_ids=None, start=None, end=None, num=None, every=1, randomly=False):
        """
        Select a number of shots according to the rules given in the arguments to the method.

        For every call to this method a new group of shots will be selected according to
        those rules until all shots have been selected. At that point, the selection will
        start again.

        Parameters
        ----------
        shot_ids : list, optional
            List of shot IDs to select from.
        start : int, optional
            Start of the slice, defaults to the first id.
        end : int, optional
            End of the slice, defaults to the last id.
        num : int, optional
            Number of shots to select every time the method is called.
        every : int, optional
            How many shots to skip in the selection, defaults to 1, which means taking all shots
            subsequently.
        randomly : bool, optional
            Whether to select the shots at random at in order, defaults to False.

        Returns
        -------
        list
            List with selected shots.

        """
        shot_ids = self.shot_ids if shot_ids is None else shot_ids
        next_slice, selection = _select_slice(self._shot_selection, shot_ids,
                                              start=start, end=end, num=num, every=every,
                                              randomly=randomly)
        self._shot_selection = selection

        return next_slice

    def filter_shot_ids(self, loop, **kwargs):
        """
        Filter out shots that have already been used in the optimisation loop.

        Parameters
        ----------
        loop : OptimisationLoop
            Current optimisation loop.
        shot_ids : list, optional
            List of shot IDs to select from.
        start : int, optional
            Start of the slice, defaults to the first id.
        end : int, optional
            End of the slice, defaults to the last id.
        num : int, optional
            Number of shots to select every time the method is called.
        every : int, optional
            How many shots to skip in the selection, defaults to 1, which means taking all shots
            subsequently.
        randomly : bool, optional
            Whether to select the shots at random at in order, defaults to False.

        Returns
        -------
        list
            List with selected shots.

        """
        shot_ids = kwargs.get('shot_ids', None)
        shot_starts = self.shot_ids if shot_ids is None else shot_ids
        next_slice, selection = _select_slice([], shot_starts, **kwargs)
        shot_ids = next_slice + selection

        block = loop.current_block
        for iter in block._iterations.values():
            try:
                iter_shots = [int(shot_id) for shot_id in iter._runs[0].losses.keys()]
                for shot_id in iter_shots:
                    if shot_id in shot_ids:
                        shot_ids.remove(shot_id)
            except KeyError:
                pass

            # Every shot in the selection has been used, the selection starts again
            if not shot_ids:
                shot_ids = next_slice + selection

        self._shot_selection = shot_ids

    def select_sequence_ids(self, start=None, end=None, num=None, every=1, randomly=False):
        """
        Select a number of sequences according to the rules given in the arguments to the method.

        For every call to this method a new group of sequences will be selected according to
        those rules until all shots have been selected. At that point, the selection will
        start again.

        Parameters
        ----------
        start : int, optional
            Start of the slice, defaults to the first id.
        end : int, optional
            End of the slice, defaults to the last id.
        num : int, optional
            Number of shots to select every time the method is called.
        every : int, optional
            How many sequences to skip in the selection, defaults to 1, which means taking all sequences
            subsequently.
        randomly : bool, optional
            Whether to select the sequences at random at in order, defaults to False.

        Returns
        -------
        list
            List with selected sequences.

        """
        next_slice, selection = _select_slice(self._sequence_selection, self.sequence_ids,
                                              start=start, end=end, num=num, every=every,
                                              randomly=randomly)
        self._sequence_selection = selection

        return next_slice

    def default(self):
        """
        Fill the container with the default configuration.

        In this case, that means that every location in the Geometry
        acts as a source once while every location acts as a receiver.

        This generates as many shots as there are locations available in the
        Geometry. Each Shot only has one source and as many receivers as locations
        are in the Geometry.

        Returns
        -------

        """
        for source in self._geometry.locations:
            receivers = self._geometry.locations

            self.add(Shot(source.id,
                          sources=[source], receivers=receivers,
                          geometry=self._geometry, problem=self.problem))

    def deallocate(self, shot_ids=None):
        """
        Deallocate memory associated with shots.

        Parameters
        ----------
        shot_ids : list, optional
            Set of shot IDs to deallocate.

        Returns
        -------

        """
        if shot_ids is None:
            shot_ids = self.shot_ids

        for shot_id in shot_ids:
            self._shots[shot_id].deallocate()

    def plot(self, **kwargs):
        """
        Plot wavelets and observed for for all shots if they are allocated.

        Parameters
        ----------
        kwargs
            Arguments for plotting.

        Returns
        -------

        """
        plot = kwargs.pop('plot', True)

        self.plot_wavelets(**kwargs)
        self.plot_observed(**kwargs)

        if plot is True:
            plotting.show()

    def _plot(self, update, **kwargs):
        try:
            import matplotlib.pyplot as plt
            from matplotlib.widgets import Slider
        except ModuleNotFoundError:
            return None

        axis = kwargs.pop('axis', None)
        if axis is not None:
            figure = axis.get_figure()
        else:
            figure, axis = plt.subplots(1, 1)

        plt.subplots_adjust(bottom=0.25)
        axis.margins(x=0)

        ax_shot = plt.axes([0.15, 0.1, 0.7, 0.03])
        if self.num_shots > 1:
            shot_step = self.shot_ids[1]-self.shot_ids[0]
        else:
            shot_step = 1
        shot_range = kwargs.pop('shot_range', (self.shot_ids[0], self.shot_ids[-1]))
        shot_step = kwargs.pop('shot_step', shot_step)
        slider = Slider(ax_shot, 'shot ID',
                        shot_range[0], shot_range[1],
                        valinit=self.shot_ids[0], valstep=shot_step)

        update = functools.partial(update, figure, axis)
        update(self.shot_ids[0])

        slider.on_changed(update)
        axis.slider = slider

        return axis

    def plot_wavelets(self, **kwargs):
        """
        Plot wavelets for for all shots if they are allocated.

        Parameters
        ----------
        kwargs
            Arguments for plotting.

        Returns
        -------

        """
        if not self.num_shots or not self.get(self.shot_ids[0]).wavelets.allocated:
            return None

        kwargs['plot'] = False

        def update(figure, axis, shot_id):
            kwargs.pop('axis', None)
            kwargs.pop('shot_range', None)
            kwargs.pop('shot_step', None)
            axis.clear()

            self.get(int(shot_id)).plot_wavelets(axis=axis, **kwargs)
            axis.set_title(axis.get_title() + ' - shot %d' % shot_id)

            figure.canvas.draw_idle()

        return self._plot(update, **kwargs)

    def plot_observed(self, **kwargs):
        """
        Plot observed for for all shots if they are allocated.

        Parameters
        ----------
        kwargs
            Arguments for plotting.

        Returns
        -------

        """
        if not self.num_shots or not self.get(self.shot_ids[0]).observed.allocated:
            return None

        kwargs['plot'] = False

        def update(figure, axis, shot_id):
            kwargs.pop('axis', None)
            kwargs.pop('shot_range', None)
            kwargs.pop('shot_step', None)
            axis.clear()

            self.get(int(shot_id)).plot_observed(axis=axis, **kwargs)
            axis.set_title(axis.get_title() + ' - shot %d' % shot_id)

            figure.canvas.draw_idle()

        return self._plot(update, **kwargs)

    def sub_problem(self, shot, sub_problem):
        """
        Create a subset object for a certain shot.

        A SubProblem contains everything that is needed to fully determine how to run a particular shot.
        This method takes care of selecting the portions of the Acquisitions that are needed
        for a given shot.

        Parameters
        ----------
        shot : Shot
            Shot for which the SubProblem is being generated.
        sub_problem : SubProblem
            Container for the sub-problem being generated.

        Returns
        -------
        Acquisitions
            Newly created Acquisitions instance.

        """
        sub_acquisitions = Acquisitions(name=self.name,
                                        geometry=sub_problem.geometry,
                                        problem=sub_problem, grid=self.grid)
        sub_acquisitions.add(shot)

        return sub_acquisitions

    def load(self, *args, **kwargs):
        """
        Load the object using ``__set_desc__`` to digest the description.

        See :class:`~mosaic.file_manipulation.h5.HDF5` for more information on the parameters of this method.

        When ``MOSAIC_ARTIFACT_ENDPOINT`` is set in the environment, the
        Acquisitions HDF5 is downloaded once from the artifact store for
        geometry parsing; per-shot ``observed`` and ``wavelets`` are wired
        to :class:`ArtifactTraces` proxies that byte-range-read from the
        same h5 in S3 on demand.

        Parameters
        ----------
        shot_ids : list, optional
            List of shot IDs to load.

        Returns
        -------

        """
        shot_ids = kwargs.pop('shot_ids', None)

        artifact_warehouse = mosaic.get_artifact_warehouse()
        if artifact_warehouse is not None:
            self._load_from_artifact_store(shot_ids=shot_ids, **kwargs)
            return

        fast = kwargs.pop('fast', False)

        prev_args, prev_kwargs = self._prev_load
        if prev_args is not None:
            args = args + prev_args[len(args):] if len(args) < len(prev_args) else args
        if prev_kwargs is not None:
            kwargs_ = prev_kwargs.copy()
            kwargs_.update(kwargs)
            kwargs = kwargs_

        filter = kwargs.pop('filter', {'shots': shot_ids} if shot_ids is not None else None)

        if not fast:
            super().load(*args, filter=filter, **kwargs)
        else:
            kwargs['parameter'] = self.name

            if filter is not None:
                shot_ids = filter['shots']
            else:
                shot_ids = self.shot_ids
            shots = self._shots

            with h5.HDF5(*args, **kwargs, mode='r') as file:
                file = file.file
                for shot_id in shot_ids:
                    shot = shots[shot_id]
                    shot_desc = file['/shots/%d' % shot_id]
                    try:
                        shot.wavelets._set_data(shot_desc['wavelets/data'][()])
                    except KeyError:
                        pass
                    try:
                        shot.observed._set_data(shot_desc['observed/data'][()])
                    except KeyError:
                        pass
                    try:
                        shot.delays._set_data(shot_desc['delays/data'][()])
                    except KeyError:
                        pass

        self._prev_load = args, kwargs

    def _load_from_artifact_store(self, shot_ids=None, **kwargs):
        """
        Download the Acquisitions HDF5 from the artifact
        store, parse geometry, and wire each shot's traces to
        :class:`ArtifactTraces` proxies. Trace data stays in the artifact
        store and is byte-range read on demand by workers.

        """

        project_name = kwargs.get('project_name', None)
        if project_name is None:
            raise RuntimeError(
                'project_name is required for artifact store acquisitions loading'
            )
        h5_key = os.environ.get(
            'STRIDE_ARTIFACT_ACQUISITIONS_KEY',
            f'{project_name}-Acquisitions.h5',
        )

        filter = kwargs.pop('filter',
                            {'shots': shot_ids} if shot_ids is not None else None)
        try:
            if self._load_from_artifact_sidecar(h5_key, filter=filter, **kwargs):
                return

            mosaic.logger().perf(
                f'Artifact store: byte-range reading acquisitions from {h5_key}'
            )

            # Byte-range reads via s3fs
            super().load(h5_key=h5_key, filter=filter, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f'Failed to load acquisitions from artifact store '
                f'(h5_key={h5_key}): {exc}'
            ) from exc

    def _load_from_artifact_sidecar(self, h5_key, filter=None, **kwargs):
        """
        Load acquisitions from ``<name>.meta.h5`` beside the Acquisitions HDF5
        in the artifact store: the same file without its traces, made where
        the data was local. It is read whole, in one request, instead of
        several byte-range requests for every shot in the big file.

        Returns False, to read the big file instead, when there is no
        sidecar or it was not made from this version of the big file
        (its ``source_size`` attribute differs, or it is older).

        """
        warehouse = mosaic.get_artifact_warehouse()
        fs = warehouse.get_fs()
        source = f'{warehouse.bucket}/{h5_key}'
        sidecar = f'{os.path.splitext(source)[0]}.meta.h5'

        try:
            sidecar_info = fs.info(sidecar)
        except FileNotFoundError:
            return False
        source_info = fs.info(source)

        if sidecar_info['LastModified'] < source_info['LastModified']:
            mosaic.logger().warn(f'Artifact store: {sidecar} is older than {source}, not used')
            return False

        with tempfile.TemporaryDirectory() as tmp:
            filename = os.path.join(tmp, os.path.basename(sidecar))
            fs.get(sidecar, filename)

            with h5.HDF5(filename=filename, mode='r') as file:
                source_size = file.file.attrs.get('source_size')
                if source_size != source_info['size']:
                    mosaic.logger().warn(f'Artifact store: {sidecar} was made for a file of '
                                         f'{source_size} bytes, not {source_info["size"]}, not used')
                    return False

                mosaic.logger().perf(f'Artifact store: reading acquisitions from {sidecar}')

                # as Saved.load, with the traces wired to the big file
                description = file.load(filter=filter)
                kwargs['parameter'] = self.name
                self.__set_desc__(description, h5_key=h5_key, filename=source, **kwargs)

        return True

    def __get_desc__(self, **kwargs):
        legacy = kwargs.pop('legacy', False)
        shot_ids = kwargs.pop('shot_ids', None)

        if legacy:
            description = {
                'num_shots': self.num_shots,
                'shots': [],
                'sequences': [],
            }

            for shot in self.shots:
                if shot_ids is not None and shot.id not in shot_ids:
                    continue
                description['shots'].append(shot.__get_desc__())

            for sequence in self.sequences:
                description['sequences'].append(sequence.__get_desc__())

        else:
            description = {
                'num_shots': self.num_shots,
                'shots': {},
                'sequences': {},
            }

            for shot in self.shots:
                if shot_ids is not None and shot.id not in shot_ids:
                    continue
                description['shots'][str(shot.id)] = shot.__get_desc__()

            for sequence in self.sequences:
                description['sequences'][str(sequence.id)] = sequence.__get_desc__()

        return description

    def __set_desc__(self, description, **kwargs):
        compressed = kwargs.pop('compressed', False)

        if 'shots' in description:
            shots = description.shots
        else:
            shots = description.values()
        if isinstance(shots, mosaic.types.Struct):
            shots = shots.values()

        for shot_desc in shots:
            if shot_desc.id not in self._shots:
                shot = Shot(shot_desc.id,
                            compressed=compressed,
                            geometry=self._geometry,
                            problem=self.problem, grid=self.grid)
                self.add(shot)

            shot = self._shots[shot_desc.id]
            shot.__set_desc__(shot_desc, compressed=compressed, **kwargs)

        if 'sequences' in description:
            sequences = description.sequences
            if isinstance(sequences, mosaic.types.Struct):
                sequences = sequences.values()

            for seq_desc in sequences:
                if seq_desc.id not in self._sequences:
                    sequence = Sequence(seq_desc.id,
                                        geometry=self._geometry,
                                        problem=self.problem, grid=self.grid)
                    self.add_sequence(sequence)

                sequence = self.get_sequence(seq_desc.id)
                sequence.__set_desc__(seq_desc, **kwargs)
