from __future__ import annotations

import pytest

from agentdesk.config import Settings
from agentdesk.llm.fake import FakeLLM
from agentdesk.service import AgentDesk


@pytest.fixture(scope="session")
def desk() -> AgentDesk:
    return AgentDesk.from_settings(Settings(docs_dir="docs/sample_policies"), llm=FakeLLM())
