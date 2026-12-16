"""Time-discounted raw replay and GPU updates, isolated from the fixed-gamma trainer."""
from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class PreparedExperience:
    experience: object
    signature: tuple
    current_counts: np.ndarray
    current_clock: np.ndarray
    current_rows: np.ndarray
    current_groups: np.ndarray
    next_counts: np.ndarray
    next_clocks: np.ndarray
    common_rows: np.ndarray
    common_groups: np.ndarray
    extra_rows: np.ndarray
    extra_groups: np.ndarray
    rewards: tuple

    @property
    def count(self):
        return len(self.rewards)


def signature(experience):
    return (id(experience.post_state), float(experience.transition_reward), bool(experience.done),
            float(experience.elapsed_seconds),
            tuple((float(r), id(s)) for r, s in (experience.next_action_evals or ())))


def _single_extra_index(rows, common):
    """Locate one extra row when the existing two-pointer merge would skip that row."""
    equal = np.all(rows[:len(common)] == common, axis=1)
    first = int(np.argmax(~equal)) if not equal.all() else len(common)
    if not np.array_equal(rows[first+1:], common[first:]):
        return None
    if first < len(common) and tuple(rows[first]) >= tuple(common[first]):
        return None
    return first


def _intersection(a, b):
    if np.array_equal(a, b):
        return a
    # Candidate states usually differ from the base fleet by just one trip.
    # Verify the full subsequence; duplicate rows and unusual ordering remain exact.
    if len(b) == len(a) + 1 and _single_extra_index(b, a) is not None:
        return a
    if len(a) == len(b) + 1:
        index = _single_extra_index(a, b)
        if index is not None:
            return np.concatenate((a[:index], a[index+1:]), axis=0)
    rows, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        x, y = tuple(a[i]), tuple(b[j])
        if x == y:
            rows.append(a[i]); i += 1; j += 1
        elif x < y:
            i += 1
        else:
            j += 1
    # Even for externally supplied unsorted groups, this is a shared subsequence.
    # It may be smaller than the maximal intersection but never drops a real row.
    return np.asarray(rows, dtype=np.float32).reshape(-1, 3)


def _difference(rows, common):
    if len(rows) == len(common) and np.array_equal(rows, common):
        return np.empty((0, 3), dtype=np.float32)
    if len(rows) == len(common) + 1:
        equal = np.all(rows[:len(common)] == common, axis=1)
        first = int(np.argmax(~equal)) if not equal.all() else len(common)
        if np.array_equal(rows[first+1:], common[first:]):
            return rows[first:first+1]
    result, i, j = [], 0, 0
    while i < len(rows):
        if j < len(common) and np.array_equal(rows[i], common[j]):
            i += 1; j += 1
        else:
            result.append(rows[i]); i += 1
    if j != len(common):
        raise ValueError('shared vehicle rows are not a subsequence of the candidate')
    return np.asarray(result, dtype=np.float32).reshape(-1, 3)


def _normalized(rows, horizon):
    result = np.array(rows, dtype=np.float32, copy=True).reshape(-1, 3)
    result[:, 2] /= float(horizon)
    return result


def prepare_experience(experience):
    state = experience.post_state
    n = len(state.in_transit_by_destination)
    candidates = [] if experience.done else list(experience.next_action_evals or ())
    states = [s for _, s in candidates]
    current = _normalized(state._vehicle_rows, state.horizon_seconds)
    current_groups = np.repeat(np.arange(n, dtype=np.int64),
                              [len(g) for g in state.in_transit_by_destination])
    if states:
        same_horizon = all(s.horizon_seconds == states[0].horizon_seconds for s in states)
        if any(len(s.in_transit_by_destination) != n for s in states):
            raise ValueError('candidate region counts differ')
        common = list(min(states, key=lambda s: s.n_in_transit).in_transit_by_destination)
        if same_horizon:
            for candidate in states:
                common = [_intersection(a, b) for a, b in zip(common, candidate.in_transit_by_destination)]
        else:
            common = [np.empty((0, 3), dtype=np.float32) for _ in range(n)]
        extras, groups = [], []
        for index, candidate in enumerate(states):
            for destination, (rows, base) in enumerate(zip(candidate.in_transit_by_destination, common)):
                delta = _difference(rows, base)
                if len(delta):
                    extras.append(_normalized(delta, candidate.horizon_seconds))
                    groups.append(np.full(len(delta), index*n + destination, dtype=np.int64))
        common_rows = _normalized(np.concatenate(common, axis=0), states[0].horizon_seconds)
        common_groups = np.repeat(np.arange(n, dtype=np.int64), [len(g) for g in common])
        next_counts = np.stack([s.vehicle_distribution_vector for s in states])
        next_clocks = np.stack([s.clock_features for s in states])
        extra_rows = np.concatenate(extras) if extras else np.empty((0, 3), np.float32)
        extra_groups = np.concatenate(groups) if groups else np.empty(0, np.int64)
    else:
        common_rows = extra_rows = np.empty((0, 3), np.float32)
        common_groups = extra_groups = np.empty(0, np.int64)
        next_counts = np.empty((0, len(state.vehicle_distribution_vector)), np.float32)
        next_clocks = np.empty((0, 1), np.float32)
    return PreparedExperience(experience, signature(experience), state.vehicle_distribution_vector,
        state.clock_features, current, current_groups, next_counts, next_clocks,
        common_rows, common_groups, extra_rows, extra_groups, tuple(float(r) for r, _ in candidates))


class RawGPUReplay:
    """A bounded FIFO pool of raw inputs, never cached neural activations."""
    def __init__(self, agent):
        self.agent = agent
        self.capacity = agent.replay_buffer.buffer.maxlen
        self.n = agent.env.n_nodes
        self.actions = max(self.n, 2)
        self.vehicles = agent.env.express_num + agent.env.premium_num
        d, v, a = agent.env.feature_spec.vehicle_count_dim, self.vehicles, self.actions
        self.fields, width = {}, 0
        fields = [('s_counts', (d,)), ('s_clocks', (1,)), ('s_vehicles', (v, 3)),
                  ('s_groups', (v,)), ('s_mask', (v,)), ('b_vehicles', (v, 3)),
                  ('b_groups', (v,)), ('b_mask', (v,)), ('x_counts', (a, d)),
                  ('x_clocks', (a, 1)), ('x_vehicles', (a, 3)), ('x_groups', (a,)),
                  ('x_mask', (a,)), ('rewards', (a,)), ('transitions', (1,)), ('counts', (1,)),
                  ('discounts', (1,))]
        for name, shape in fields:
            size = math.prod(shape)
            self.fields[name] = (width, width+size, shape)
            width += size
        self.width = width
        self.bytes = self.capacity * width * 4
        free, _ = torch.cuda.mem_get_info(agent.device)
        budget = min(agent.gpu_replay_memory_mb * 1024**2, free * 0.7)
        if self.bytes > budget:
            raise MemoryError(f'raw GPU replay needs {self.bytes/1024**2:.0f} MiB; budget {budget/1024**2:.0f} MiB')
        if self.actions * self.n * agent.batch_size >= 2**24:
            raise ValueError('pooling indices exceed exact float32 integer range')
        self.data = torch.empty((self.capacity, width), dtype=torch.float32, device=agent.device)
        self.host = torch.empty(width, dtype=torch.float32, pin_memory=True)
        self.ids, self.metadata, self.references = {}, {}, {}
        self.next_slot = 0
        self.upload_done = None
        self.scale = agent.REWARD_SCALE
        self.beta_per_second = agent.beta_per_second

    def view(self, row, name):
        start, end, shape = self.fields[name]
        return row[start:end].reshape(shape)

    def wait(self):
        if self.upload_done is not None and not self.upload_done.query():
            self.upload_done.synchronize()

    def put(self, prepared, evicted=None):
        key = id(prepared.experience)
        if key in self.ids and self.metadata[key][0] == prepared.signature:
            return
        self.wait()
        if key in self.ids:
            slot = self.ids[key]
        elif evicted is not None and id(evicted) in self.ids:
            old = id(evicted)
            slot = self.ids.pop(old)
            self.metadata.pop(old); self.references.pop(old)
        else:
            if self.next_slot >= self.capacity:
                raise RuntimeError('GPU replay and CPU FIFO are out of sync')
            slot = self.next_slot
            self.next_slot += 1
        valid = (len(prepared.current_rows) <= self.vehicles and len(prepared.common_rows) <= self.vehicles
                 and len(prepared.extra_rows) <= self.actions and prepared.count <= self.actions)
        if valid:
            row = self.host.numpy()
            row.fill(0)
            self.view(row, 's_counts')[:] = prepared.current_counts
            self.view(row, 's_clocks')[:] = prepared.current_clock
            for prefix, rows, groups, capacity, total_groups in (
                ('s_', prepared.current_rows, prepared.current_groups, self.vehicles, self.n),
                ('b_', prepared.common_rows, prepared.common_groups, self.vehicles, self.n),
                ('x_', prepared.extra_rows, prepared.extra_groups, self.actions, self.actions*self.n)):
                self.view(row, prefix+'groups')[:] = np.arange(capacity) % total_groups
                self.view(row, prefix+'vehicles')[:len(rows)] = rows
                self.view(row, prefix+'groups')[:len(rows)] = groups
                self.view(row, prefix+'mask')[:len(rows)] = 1
            self.view(row, 'transitions')[:] = self.agent._scale_reward(prepared.experience.transition_reward)
            self.view(row, 'discounts')[:] = self.agent.discount_factor(prepared.experience.elapsed_seconds)
            self.view(row, 'counts')[:] = prepared.count
            if prepared.count:
                self.view(row, 'x_counts')[:prepared.count] = prepared.next_counts
                self.view(row, 'x_clocks')[:prepared.count] = prepared.next_clocks
                self.view(row, 'rewards')[:prepared.count] = [self.agent._scale_reward(r) for r in prepared.rewards]
            self.data[slot].copy_(self.host, non_blocking=True)
            if self.upload_done is None:
                self.upload_done = torch.cuda.Event()
            self.upload_done.record(torch.cuda.current_stream(self.agent.device))
        self.ids[key] = slot
        self.references[key] = prepared.experience
        self.metadata[key] = (prepared.signature, valid, len(prepared.current_rows), prepared.count)


class _SharedRuntimeMixin:
    def __init__(self, agent, batch_type, pack_type):
        super().__init__(agent)
        self.batch_type, self.pack_type = batch_type, pack_type
        self.pool = None
        self.pool_attempted = False
        self.path = None
        self.padding = {}
        self.host_indices = torch.empty(agent.batch_size, dtype=torch.long, pin_memory=True)
        self.indices = torch.empty(agent.batch_size, dtype=torch.long, device=agent.device)
        self.rows = torch.arange(agent.batch_size, device=agent.device).unsqueeze(1)
        self.pool_fallback_reason = None
        self.replay_generation = agent.replay_buffer.generation

    def close(self):
        if self.pool is not None:
            self.pool.wait()

    def on_insert(self, experience, evicted):
        self._check_generation()
        if self.pool is not None:
            self.pool.put(self.agent.replay_buffer.prepared_for(experience), evicted)

    def _check_generation(self):
        if self.replay_generation != self.agent.replay_buffer.generation:
            self.close()
            self.pool = None
            self.pool_attempted = False
            self.key = self.graph = None
            self.capture_attempted = False
            self.replay_generation = self.agent.replay_buffer.generation

    def _ensure_pool(self):
        self._check_generation()
        if self.pool is not None and (self.pool.scale != self.agent.REWARD_SCALE
                                     or self.pool.beta_per_second != self.agent.beta_per_second):
            self.close(); self.pool = None; self.pool_attempted = False
            self.graph = None; self.capture_attempted = False
        if self.pool_attempted or not self.agent.gpu_replay:
            return
        self.pool_attempted = True
        try:
            pool = RawGPUReplay(self.agent)
            for experience in self.agent.replay_buffer.buffer:
                pool.put(self.agent.replay_buffer.prepared_for(experience))
            self.pool = pool
            self.agent.logger.info('GPU raw replay: %.2f GiB, capacity=%d', pool.bytes/1024**3, pool.capacity)
        except (MemoryError, torch.cuda.OutOfMemoryError, ValueError) as error:
            self.pool_fallback_reason = str(error)
            self.agent.logger.warning('GPU replay unavailable; using shared encoding with CPU replay: %s', error)

    def _shared_allocate(self, key):
        _, actions, current, common, extras, empty, has_next, _, _ = key
        b = self.agent.batch_size
        fields = self._fields('s_', b, current) + self._fields('b_', b, common) + self._fields('x_', b*actions, extras)
        fields += [('rewards', (b, actions), torch.float32), ('transitions', (b,), torch.float32),
                   ('counts', (b,), torch.float32), ('discounts', (b,), torch.float32)]
        self.pack = self.pack_type(fields, self.device)
        self.current_batch = self._batch(self.pack, 's_', empty)
        self.common_batch = self._batch(self.pack, 'b_')
        self.extra_batch = self._batch(self.pack, 'x_')
        self.columns = torch.arange(actions, device=self.device).unsqueeze(0)
        self.padding = {prefix: np.arange(len(self.pack.arrays[prefix+'groups']), dtype=np.int64) %
                        (len(self.pack.arrays[prefix+'counts'])*self.agent.env.n_nodes)
                        for prefix in ('s_', 'b_', 'x_')}
        self.key = key
        self.graph = None; self.capture_attempted = False

    def _clear(self, prefix):
        for name in ('counts', 'clocks', 'vehicles', 'mask'):
            self.pack.arrays[prefix+name].fill(0)
        self.pack.arrays[prefix+'groups'][:] = self.padding[prefix]

    def _shared_inputs(self, entries):
        a = max(2, self.agent.env.n_nodes, max(p.count for p in entries))
        sizes = [sum(len(p.current_rows) for p in entries), sum(len(p.common_rows) for p in entries),
                 sum(len(p.extra_rows) for p in entries)]
        previous = self.key[2:5] if self.key and self.key[0] == 'shared' else (0, 0, 0)
        caps = [max(self._capacity(size), old) for size, old in zip(sizes, previous)]
        key = ('shared', a, *caps, sizes[0] == 0, any(p.count for p in entries),
               self.agent.beta_per_second, self.agent.REWARD_SCALE)
        if key != self.key:
            self._shared_allocate(key)
        for prefix in ('s_', 'b_', 'x_'):
            self._clear(prefix)
        arrays = self.pack.arrays
        arrays['rewards'].fill(0); arrays['counts'].fill(0)
        offsets = dict(s_=0, b_=0, x_=0)
        n = self.agent.env.n_nodes
        for row, p in enumerate(entries):
            arrays['s_counts'][row] = p.current_counts
            arrays['s_clocks'][row] = p.current_clock
            for prefix, rows, groups, offset in (
                ('s_', p.current_rows, p.current_groups, row*n),
                ('b_', p.common_rows, p.common_groups, row*n),
                ('x_', p.extra_rows, p.extra_groups, row*a*n)):
                sl = slice(offsets[prefix], offsets[prefix]+len(rows))
                arrays[prefix+'vehicles'][sl] = rows
                arrays[prefix+'groups'][sl] = groups + offset
                arrays[prefix+'mask'][sl] = 1
                offsets[prefix] += len(rows)
            arrays['transitions'][row] = self.agent._scale_reward(p.experience.transition_reward)
            arrays['discounts'][row] = self.agent.discount_factor(p.experience.elapsed_seconds)
            if p.count:
                start = row*a
                arrays['x_counts'][start:start+p.count] = p.next_counts
                arrays['x_clocks'][start:start+p.count] = p.next_clocks
                arrays['counts'][row] = p.count
                arrays['rewards'][row, :p.count] = [self.agent._scale_reward(r) for r in p.rewards]
        self.pack.copy()

    def _resident_inputs(self, entries):
        key = ('resident', not any(len(p.current_rows) for p in entries), any(p.count for p in entries),
               self.agent.beta_per_second, self.agent.REWARD_SCALE)
        if key != self.key:
            self.key = key
            self.graph = None; self.capture_attempted = False
        self.host_indices.numpy()[:] = [self.pool.ids[id(p.experience)] for p in entries]
        self.indices.copy_(self.host_indices, non_blocking=True)

    def _resident_batches(self):
        pool, b, n, a = self.pool, self.agent.batch_size, self.agent.env.n_nodes, self.pool.actions
        raw = pool.data.index_select(0, self.indices)
        def field(name):
            start, end, shape = pool.fields[name]
            return raw[:, start:end].reshape((b,)+shape)
        def batch(prefix, size, empty=False):
            if prefix == 'b_':
                # Common rows use only the batch shape; the head receives x_counts/x_clocks.
                counts, clocks = field('s_counts'), field('s_clocks')
            else:
                counts = field(prefix+'counts').reshape(size, -1)
                clocks = field(prefix+'clocks').reshape(size, 1)
            vehicles = field(prefix+'vehicles').reshape(-1, 3)
            groups = (field(prefix+'groups') + self.rows*(a*n if prefix == 'x_' else n)).long().reshape(-1)
            mask = field(prefix+'mask').reshape(-1)
            if empty:
                vehicles, groups, mask = vehicles[:0], groups[:0], mask[:0]
            return self.batch_type(counts, clocks, vehicles, groups, n, mask)
        return (batch('s_', b, self.key[1]), batch('b_', b), batch('x_', b*a),
                field('transitions').squeeze(1), field('counts'), field('rewards'),
                field('discounts').squeeze(1), a, self.key[2])

    def _step(self):
        agent = self.agent
        if self.path == 'resident':
            current, base, extra, transitions, counts, rewards, discounts, actions, has_next = self._resident_batches()
        else:
            current, base, extra = self.current_batch, self.common_batch, self.extra_batch
            t = self.pack.tensors
            transitions, counts, rewards = t['transitions'], t['counts'].unsqueeze(1), t['rewards']
            discounts = t['discounts']
            actions, has_next = self.key[1], self.key[-3]
        with torch.no_grad():
            if has_next:
                net = agent.target_network
                pooled = (net.encode_vehicles(base).view(agent.batch_size, 1, -1) +
                          net.encode_vehicles(extra).view(agent.batch_size, actions, -1)).reshape(agent.batch_size*actions, -1)
                x = torch.cat((net.input_norm(extra.vehicle_counts), extra.clocks, pooled), dim=-1)
                for layer in net.layers:
                    x = net.activation(layer(x))
                values = net.output_layer(x).view(agent.batch_size, actions)
                columns = torch.arange(actions, device=self.device).unsqueeze(0)
                q = (values + rewards).masked_fill(columns >= counts, -torch.inf)
                targets = torch.where(counts.squeeze(1) > 0,
                    transitions + discounts*q.max(dim=1).values, transitions)
            else:
                targets = transitions
            self.targets = targets.unsqueeze(1)
        predicted = agent.value_network(current)
        loss = F.smooth_l1_loss(predicted, self.targets, beta=getattr(agent, "smooth_l1_beta", 500.0))
        agent.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.value_network.parameters(), max_norm=getattr(agent, "grad_clip_norm", 1.0))
        agent.optimizer.step()
        self.loss = loss.detach()

    def run(self, batch):
        entries = [self.agent.replay_buffer.prepared_for(e) for e in batch]
        self._ensure_pool()
        if self.pool is not None:
            for entry in entries:
                self.pool.put(entry)
        resident = self.pool is not None and all(self.pool.metadata[id(p.experience)][1] for p in entries)
        self.path = 'resident' if resident else 'shared'
        if resident:
            self._resident_inputs(entries)
        else:
            self._shared_inputs(entries)
        if self.use_graph and not self.capture_attempted:
            self._capture()
        if self.graph is None:
            self._step()
        else:
            self.graph.replay()
        # A scalar readback also fences pinned-index reuse; raw features stay on the device.
        return self.loss.item()


_engine_types = {}


def create_engine(agent, batch_type, pack_type, base_type):
    if base_type not in _engine_types:
        _engine_types[base_type] = type('SharedVehicleRuntime', (_SharedRuntimeMixin, base_type), {})
    return _engine_types[base_type](agent, batch_type, pack_type)
