"""A manual ``/compress`` owns the phase pair its viewer acts on.

``session.mutate(compress)`` summarizes outside ``compress_context``: a throwaway compressor and no
agent, so ``_announce_compression_start`` and the agent's ``compaction_callback`` never run for it.
The editor that asked for the compaction was therefore told nothing while it held its input — the
row it writes from ``_meta.hermes.compaction`` had no start, and nothing to retire. These pin the
phases the mutation path now publishes, and that a start never outlives an attempt that compacted
nothing.
"""
import asyncio
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from gateway.session_mutation_compress import announce_compaction_phase, prepare_compress

# What happened, in the order the compression did it: a viewer must be told before the long part.
ORDER = []


class _Stream:
    """The session's execution stream, recording the frames a viewer would receive."""

    def __init__(self):
        self.frames = []

    def publish(self, session_id, payload, event_type=None):
        self.frames.append((session_id, event_type, dict(payload)))
        if event_type == 'compaction.update':
            ORDER.append('phase:' + str(payload.get('phase')))
        return True


class _Exploding:
    def publish(self, *args, **kwargs):
        raise RuntimeError('the viewer went away mid-compaction')


class _Compressor:
    """The throwaway compressor; ``answer`` decides whether the attempt removed anything."""

    answer = []
    seen = None

    def __init__(self, *args, **kwargs):
        pass

    def compress(self, messages, **kwargs):
        ORDER.append('summarize')
        type(self).seen = list(messages)
        return list(type(self).answer)


class _Policy:
    safe_mode = False

    def __init__(self, config):
        self._config = config

    def config(self, authority):
        return self._config


class _Conversation:
    """The stored transcript as the storage interface hands it back: message objects."""

    def __init__(self, messages):
        self._messages = messages

    def read_conversation(self, session_id, *args, **kwargs):
        return [SimpleNamespace(as_openai_message=lambda m=m: dict(m)) for m in self._messages]


class _Sessions:
    """Session rows; ``generation`` decides whether this turn owns the projection."""

    def __init__(self, generation=None):
        self._generation = generation

    def get(self, session_id):
        if self._generation is None:
            return None
        return SimpleNamespace(runtime_generation=self._generation, system_prompt=None, tool_pin=None)


class _Store:
    """Just enough of the persistence handle ``prepare_compress`` reads."""

    def __init__(self, messages, generation=None):
        self.messages = _Conversation(messages)
        self.sessions = _Sessions(generation)


def _live(stream=None):
    return SimpleNamespace(route='route-1', source=SimpleNamespace(platform='cli'),
                           event_stream=stream if stream is not None else _Stream())


def _phases(stream):
    return [payload['phase'] for _, kind, payload in stream.frames if kind == 'compaction.update']


def _authority(messages):
    runtime = ('model-1', {'base_url': '', 'api_key': 'k', 'provider': 'p', 'api_mode': ''})
    return SimpleNamespace(db=None, persistence=_Store(messages), profile_id='default',
                           runner=SimpleNamespace(_resolve_session_agent_runtime=lambda **kwargs: runtime))


def _drive(monkeypatch, messages):
    import agent.context_compressor as compressor_module
    from gateway import session_policy

    ORDER.clear()
    monkeypatch.setattr(compressor_module, 'ContextCompressor', _Compressor)
    monkeypatch.setattr(session_policy, 'restore_policy',
                        lambda receipt: _Policy({'compression': {'protect_first_n': 1, 'protect_last_n': 1}}))

    @contextmanager
    def _scope(policy, **kwargs):
        yield

    monkeypatch.setattr(session_policy, 'policy_scope', _scope)
    live = _live()
    prepared = {'snapshot': {'target': 'stored-1', 'receipt': {'policy': {}}}}
    result = asyncio.run(prepare_compress(_authority(messages), live, {}, prepared))
    return result, live.event_stream


TWO_TURNS = [{'role': 'user', 'content': 'hello ' * 200},
             {'role': 'assistant', 'content': 'reply ' * 200}]


def test_a_phase_is_one_frame_on_the_sessions_own_stream():
    stream = _Stream()
    announce_compaction_phase(_live(stream), 'stored-1', 'started', 'Compacting context')
    assert stream.frames == [('stored-1', 'compaction.update', {'phase': 'started', 'text': 'Compacting context'})]


@pytest.mark.parametrize('live', [None, SimpleNamespace(route='route-1', source=object(),
                                                       event_stream=_Exploding())])
def test_a_phase_that_cannot_be_published_never_fails_the_compression(live):
    announce_compaction_phase(live, 'stored-1', 'started', '')


def test_the_summary_is_announced_before_it_is_written(monkeypatch):
    _Compressor.answer = [{'role': 'assistant', '_compressed_summary': 'SUMMARY_RETAINED_FACTS'}]
    result, stream = _drive(monkeypatch, TWO_TURNS)
    assert ORDER == ['phase:started', 'summarize']
    assert _Compressor.seen, 'the compressor was never given the history'
    # The start is the prepare step's; the terminal edge belongs to the commit that persists it.
    assert _phases(stream) == ['started']
    assert result['messages'], 'a compaction that removed something must hand back the new history'


def test_a_compression_that_removed_nothing_retires_its_phase(monkeypatch):
    _Compressor.answer = [{'role': 'user', 'content': 'hello'}]
    result, stream = _drive(monkeypatch, TWO_TURNS)
    assert result['status'] == 'noop'
    assert _phases(stream) == ['started', 'aborted'], 'a start with no summary would leave the row running'


def test_the_commit_closes_the_row_it_opened(monkeypatch):
    from gateway import session_mutations
    from gateway import session_usage

    monkeypatch.setattr(session_usage, 'note_compression', lambda *args, **kwargs: None)
    monkeypatch.setattr(session_mutations, '_project_committed', lambda *args, **kwargs: None)
    authority = SimpleNamespace(persistence=_Store([], generation=3),
                                runner=SimpleNamespace(_evict_cached_agent=lambda route: None))
    ref = SimpleNamespace(session_id='stored-1')
    result = {'execution_generation': 3}

    committed = _Stream()
    asyncio.run(session_mutations._project_result(
        authority, ref, _live(committed), {'operation': 'compress'}, result, None, applied=True))
    assert _phases(committed) == ['done']

    refused = _Stream()
    asyncio.run(session_mutations._project_result(
        authority, ref, _live(refused), {'operation': 'compress'}, result, None, applied=False))
    assert _phases(refused) == ['aborted'], 'a refused commit must not leave the row running'
