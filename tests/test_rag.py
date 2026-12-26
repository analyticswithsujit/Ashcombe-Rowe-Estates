import pytest

from src.rag import NOT_FOUND, FaqIndex, answer_faq


@pytest.fixture(scope="module")
def index(faqs):
    return FaqIndex(faqs)            # keywords only: no key, no network


@pytest.mark.parametrize("question, faq_id", [
    ("When was the company founded?", "FAQ-003"),
    ("What is your head office phone number?", "FAQ-008"),
    ("Richmond branch address", "FAQ-016"),
    ("Chelsea branch opening hours", "FAQ-023"),
    ("Do you charge buyers a fee?", "FAQ-032"),
    ("What are your selling fees?", "FAQ-040"),
    ("Do you offer lettings?", "FAQ-044"),
    ("Is the valuation free?", "FAQ-039"),
    ("What about stamp duty?", "FAQ-045"),
])
def test_every_category_without_a_model(index, question, faq_id):
    assert answer_faq(question, index).faq_ids == (faq_id,)


@pytest.mark.parametrize("question", [
    "Do you sell cars?", "What is the weather in Paris?", "Write me a poem", "hello", "",
    "yes", "no thanks", "Where is your Oxford office?", "What do you do with my details?"])
def test_out_of_scope_gives_office_number(index, question):
    answer = answer_faq(question, index)
    assert not answer.found and answer.text == NOT_FOUND


def test_answer_text_comes_from_the_csv(index):
    answer = answer_faq("fees", index, select=lambda q, c: ["FAQ-040"] if any(
        f.faq_id == "FAQ-040" for f in c) else [c[0].faq_id])
    assert answer.text == index.faqs[answer.faq_ids[0]].answer


def test_made_up_ids_are_dropped(index):
    assert not answer_faq("selling fees", index, select=lambda q, c: ["FAQ-999"]).found


def test_model_failure_falls_back_to_keywords(index):
    def broken(question, candidates):
        raise TimeoutError("rate limited")

    assert answer_faq("What are your selling fees?", index, broken).faq_ids == ("FAQ-040",)


def test_contact_details_never_reach_the_model(index):
    seen = []
    answer_faq("I am asha@example.com on 07700 900123, what are your selling fees?",
               index, select=lambda q, c: seen.append(q) or [])
    assert "asha@example.com" not in seen[0] and "900123" not in seen[0]


def test_vector_store_is_built_once_and_reused(faqs, fake_embeddings, tmp_path):
    first = FaqIndex(faqs, fake_embeddings, persist_dir=tmp_path)
    second = FaqIndex(faqs, fake_embeddings, persist_dir=tmp_path)
    assert first.uses_vectors and second.uses_vectors
    assert len(second._store.get()["ids"]) == len(faqs)
    assert "FAQ-040" in [f.faq_id for f in second.search("What are your selling fees?")]


def test_bad_embeddings_do_not_crash(faqs, tmp_path):
    index = FaqIndex(faqs, embeddings=object(), persist_dir=tmp_path)
    assert answer_faq("What are your selling fees?", index).found
