"""Versioned camera sampling with serializable geometry replay state."""
import random
import math


class CaptureSampler:
    def __init__(self, indices, refinement_indices, seed, total_updates, replay_fraction=.25, detail_start_fraction=.75):
        self.indices = tuple(indices)
        self.refinement_indices = tuple(refinement_indices)
        self.total_updates = total_updates
        self.replay_fraction = replay_fraction
        self.detail_start_fraction = detail_start_fraction
        self.uniform_rng = random.Random(seed)
        self.replay_rng = random.Random(seed ^ 2654435761)
        self.ema = {index: 1.0 for index in indices}
        self.usage = {index: 0 for index in indices}
        self.refinement_usage = {index: 0 for index in indices}
        self.draws = {'uniform': 0, 'geometry_replay': 0}

    def draw(self, update):
        refining = update > int(self.total_updates * self.detail_start_fraction)
        active = self.refinement_indices if refining else self.indices
        replay = update > self.total_updates * .5 and self.replay_rng.random() < self.replay_fraction
        if replay:
            index = self.replay_rng.choices(active, weights=[.01 + min(max(self.ema[i], 0), 1) for i in active])[0]
        else:
            index = active[self.uniform_rng.randrange(len(active))]
        self.draws['geometry_replay' if replay else 'uniform'] += 1
        self.usage[index] += 1
        self.refinement_usage[index] += refining
        return index

    def observe(self, index, score):
        self.ema[index] = .9 * self.ema[index] + .1 * score

    def state_dict(self):
        return dict(ema=self.ema.copy(), usage=self.usage.copy(), refinement_usage=self.refinement_usage.copy(),
            draws=self.draws.copy(), uniform_rng=self.uniform_rng.getstate(), replay_rng=self.replay_rng.getstate())

    def load_state_dict(self, state):
        if (any(set(state[name]) != set(self.indices) for name in ('ema', 'usage', 'refinement_usage')) or
                any(not math.isfinite(value) or value < 0 for value in state['ema'].values()) or
                any(isinstance(value, bool) or not isinstance(value, int) or value < 0
                    for name in ('usage', 'refinement_usage', 'draws') for value in state[name].values()) or
                set(state['draws']) != {'uniform', 'geometry_replay'} or
                sum(state['usage'].values()) != sum(state['draws'].values())):
            raise ValueError('Invalid Capture sampler checkpoint state')
        for name in ('ema', 'usage', 'refinement_usage', 'draws'):
            setattr(self, name, state[name].copy())
        self.uniform_rng.setstate(state['uniform_rng'])
        self.replay_rng.setstate(state['replay_rng'])
