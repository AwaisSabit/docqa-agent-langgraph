import pytest

from docqa_agent.documents import Document, DocumentStore, sample_store
from docqa_agent.graph import DocQAAgent
from docqa_agent.mock_model import ExtractiveMockChatModel


@pytest.fixture()
def store():
    return sample_store()


@pytest.fixture()
def agent(store):
    return DocQAAgent(store=store, model=ExtractiveMockChatModel())


@pytest.fixture()
def small_store():
    return DocumentStore(
        documents=[
            Document(
                name="office.md",
                text=(
                    "The office opens at 9 in the morning.\n\n"
                    "Visitors sign in at the front desk and wear a badge.\n\n"
                    "The meeting room seats twelve people."
                ),
            ),
            Document(
                name="garden.md",
                text=(
                    "Tomatoes need full sun and regular watering.\n\n"
                    "Herbs grow well in pots near the kitchen door."
                ),
            ),
        ]
    )
