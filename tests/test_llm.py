from talent_scout.config import Settings
from talent_scout.llm import Deps, get_llm
from talent_scout.schemas import ClarityAssessment


def test_legacy_nemotron_name_maps_to_live_nvidia_model(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-token")
    client = get_llm(Settings(llm_provider="nvidia", llm_model="nvidia/nemotron-3-ultra"))
    assert client.model_name == "nvidia/nemotron-3-ultra-550b-a55b"
    assert client.temperature == 0.1


def test_nvidia_structured_outputs_use_function_calling():
    methods = []

    class Model:
        def with_structured_output(self, schema, *, method):
            methods.append(method)

            class Structured:
                def invoke(self, _messages):
                    return schema(is_clear=True)

            return Structured()

    deps = Deps(llm=Model(), jobs=None, settings=Settings(llm_provider="nvidia"))
    result = deps.structured(ClarityAssessment, [])
    assert result.is_clear and methods == ["function_calling"]
