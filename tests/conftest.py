import pytest

from talent_scout.config import Settings
from talent_scout.llm import Deps
from talent_scout.runner import ScoutRunner
from talent_scout.testing.fakes import RuleBasedLLM, SyntheticAdzunaClient


@pytest.fixture
def make_runner():
    def _make(total=120, kind="data", llm=None, client=None, **settings):
        deps = Deps(llm=llm or RuleBasedLLM(), adzuna=client or SyntheticAdzunaClient(total=total, kind=kind),
                    settings=Settings(**settings), synthetic=True)
        return ScoutRunner(deps), deps
    return _make
