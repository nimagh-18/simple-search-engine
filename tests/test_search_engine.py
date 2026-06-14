"""
تست‌های جامع موتور جستجو
=========================
این فایل عملکرد کامل سیستم را از طریق ۳۰+ تست‌کیس پوشش می‌دهد.

دسته‌بندی تست‌ها:
  T1  - کوئری ساده (exact word)
  T2  - عملگر AND
  T3  - عملگر OR
  T4  - عملگر NOT
  T5  - ترکیب عملگرها (Compound)
  T6  - Wildcard prefix  (soft*)
  T7  - Wildcard suffix  (*tems)
  T8  - Wildcard infix   (*rypt*)
  T9  - Wildcard دو-طرفه (ne*k)
  T10 - Phrase Query
  T11 - Phrase + Wildcard
  T12 - Wildcard + Boolean ترکیبی
  T13 - Phrase + Boolean ترکیبی
  T14 - کوئری‌های کاملاً مرکب
  T15 - Edge Cases و خطاها
  T16 - تست‌های یونیت جدید (unit tests مستقل)

اجرا:
    python -m pytest tests/test_search_engine.py -v
    python -m pytest tests/test_search_engine.py -v --tb=short
"""

# ── تنظیم مسیر پروژه ──────────────────────────────────────────────────────────
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from simple_search_engine.indexing.kgram_index import kgram_index
from simple_search_engine.query.evaluater import QueryEvaluator
from simple_search_engine.query.parser import QueryParser
from simple_search_engine.query.search_engine import QueryOps, intersect
from simple_search_engine.query.tokenizer import TokenStream, TokenTypes
from simple_search_engine.ranking.ranking import rank_documents
from simple_search_engine.utils import JsonWrapper

# ══════════════════════════════════════════════════════════════════════════════
# Fixture: بارگذاری یک‌بارهٔ منابع برای تمام تست‌ها
# ══════════════════════════════════════════════════════════════════════════════


@pytest.fixture(scope="session")
def resources():
    json_wrapper = JsonWrapper("utf-8")

    base = Path(__file__).parent.parent
    inv = json_wrapper.load(base / ".invert_index.json")
    tfidf = json_wrapper.load(base / ".tfidf_vectors.json")
    kg = json_wrapper.load(base / ".kgram_index.json")
    return inv, tfidf, kg


def run_query(raw_query: str, resources) -> list[int]:
    """کوئری را اجرا و لیست مرتب doc_id ها را برمی‌گرداند."""
    inv, tfidf, kg = resources
    parser = QueryParser(raw_query)
    ast = parser.parse()
    evaluator = QueryEvaluator(inv, tfidf, kg)
    result = ast.accept(evaluator)
    return sorted(result.keys())


# ══════════════════════════════════════════════════════════════════════════════
# T1 — کوئری ساده (Exact Word)
# ══════════════════════════════════════════════════════════════════════════════


class TestExactWord:
    """جستجوی مستقیم یک کلمه در ایندکس معکوس."""

    def test_single_term_software(self, resources):
        """کلمه‌ای با ۹ سند — پرتکرارترین کلمه در حوزه CS."""
        result = run_query("software", resources)
        assert result == [1, 6, 19, 29, 32, 33, 36, 37, 41]

    def test_single_term_retrieval(self, resources):
        """کلمه‌ای نادر — فقط در ۲ سند IR موجود است."""
        result = run_query("retrieval", resources)
        assert result == [1, 17]

    def test_single_term_blockchain(self, resources):
        """کلمه‌ای تخصصی در حوزه رمزارز/بلاکچین."""
        result = run_query("blockchain", resources)
        assert result == [5, 15, 50]

    def test_single_term_quantum(self, resources):
        """کلمه‌ای در حوزه فیزیک کوانتوم."""
        result = run_query("quantum", resources)
        assert result == [30, 43, 45]

    def test_single_term_not_found(self, resources):
        """کلمه‌ای که اصلاً در corpus نیست — باید خالی برگردد."""
        result = run_query("zzxnonsenseword", resources)
        assert result == []

    def test_single_term_case_insensitive(self, resources):
        """tokenizer باید همه چیز را lowercase کند؛ نتیجه یکسان باشد."""
        lower = run_query("software", resources)
        upper = run_query("SOFTWARE", resources)
        mixed = run_query("SoFtWaRe", resources)
        assert lower == upper == mixed


# ══════════════════════════════════════════════════════════════════════════════
# T2 — عملگر AND
# ══════════════════════════════════════════════════════════════════════════════


class TestAND:
    """تقاطع دو مجموعهٔ posting list."""

    def test_and_software_machine(self, resources):
        """تقاطع software ∩ machine — فقط doc13 هر دو را دارد."""
        result = run_query("software & machine", resources)
        assert result == [6]

    def test_and_network_security(self, resources):
        """شبکه و امنیت — حوزهٔ مشترک."""
        result = run_query("network & security", resources)
        assert result == [3, 4, 9, 29, 37]

    def test_and_no_intersection(self, resources):
        """دو مجموعه بدون هیچ عضو مشترک — نتیجه خالی."""
        result = run_query("blockchain & quantum", resources)
        assert result == []

    def test_and_three_terms(self, resources):
        """AND زنجیری سه کلمه — AND چپ‌به‌راست ارزیابی می‌شود."""
        result = run_query("data & security & network", resources)
        assert result == [3, 4, 9, 29, 37]


# ══════════════════════════════════════════════════════════════════════════════
# T3 — عملگر OR
# ══════════════════════════════════════════════════════════════════════════════


class TestOR:
    """اجتماع دو مجموعهٔ posting list."""

    def test_or_retrieval_blockchain(self, resources):
        """اجتماع دو مجموعهٔ کم‌تکرار."""
        result = run_query("retrieval | blockchain", resources)
        assert result == [1, 5, 15, 17, 50]

    def test_or_quantum_blockchain(self, resources):
        """OR دو حوزهٔ متفاوت — بدون عضو مشترک."""
        result = run_query("quantum | blockchain", resources)
        assert result == [5, 15, 30, 43, 45, 50]

    def test_or_includes_both(self, resources):
        """OR باید اسناد یک‌طرفه و مشترک را هر دو شامل شود."""
        r_net = set(run_query("network", resources))
        r_enc = set(run_query("encryption", resources))
        r_or = set(run_query("network | encryption", resources))
        assert r_or == r_net | r_enc

    def test_or_idempotent(self, resources):
        """X | X باید برابر X باشد."""
        single = run_query("machine", resources)
        doubled = run_query("machine | machine", resources)
        assert single == doubled


# ══════════════════════════════════════════════════════════════════════════════
# T4 — عملگر NOT
# ══════════════════════════════════════════════════════════════════════════════


class TestNOT:
    """مکمل‌گیری — تمام اسناد منهای مجموعهٔ داده‌شده."""

    def test_not_security(self, resources):
        """مکمل security در ۵۰ سند."""
        inv, tfidf, kg = resources
        all_ids = set(tfidf.keys())
        sec_ids = set(run_query("security", resources))
        result = run_query("!security", resources)
        assert set(result) == all_ids - sec_ids

    def test_not_rare_term(self, resources):
        """NOT کلمه‌ای با ۲ سند — باید ۴۸ سند برگردد."""
        result = run_query("!retrieval", resources)
        assert len(result) == 48

    def test_not_nonexistent_term(self, resources):
        """NOT کلمه‌ای که اصلاً نیست — باید همهٔ ۵۰ سند برگردد."""
        result = run_query("!zzxnonsenseword", resources)
        assert len(result) == 50

    def test_double_not(self, resources):
        """!!X باید برابر X باشد (دوبار NOT = اصل مجموعه)."""
        original = run_query("software", resources)
        double_not = run_query("!!software", resources)
        assert original == double_not


# ══════════════════════════════════════════════════════════════════════════════
# T5 — ترکیب عملگرها (Compound Boolean)
# ══════════════════════════════════════════════════════════════════════════════


class TestCompoundBoolean:
    """اولویت عملگر و پرانتزگذاری."""

    def test_network_and_security_or_encryption(self, resources):
        """network & (security | encryption) — پرانتز اولویت دارد."""
        result = run_query("network & (security | encryption)", resources)
        assert result == [3, 4, 9, 29, 37]

    def test_blockchain_or_quantum_not_network(self, resources):
        """(blockchain | quantum) & !network — ترکیب OR+AND+NOT."""
        result = run_query("(blockchain | quantum) & !network", resources)
        assert result == [15, 30, 43, 45, 50]

    def test_not_machine_or_learning(self, resources):
        """!(machine | learning) — NOT روی یک OR."""
        result = run_query("!(machine | learning)", resources)
        inv, tfidf, _ = resources
        all_ids = set(tfidf.keys())
        ml_ids = set(run_query("machine | learning", resources))
        assert set(result) == all_ids - ml_ids

    def test_precedence_and_over_or(self, resources):
        """A | B & C باید A | (B & C) باشد، نه (A | B) & C."""
        explicit = run_query("retrieval | (network & security)", resources)
        implicit = run_query("retrieval | network & security", resources)
        assert explicit == implicit

    def test_deeply_nested_parens(self, resources):
        """((A & B) | (C & D)) — تودرتوی دو سطح.
        software & machine = [6], network & security = [3,4,9,29,37]."""
        result = run_query("(software & machine) | (network & security)", resources)
        assert result == [3, 4, 6, 9, 29, 37]


# ══════════════════════════════════════════════════════════════════════════════
# T6 — Wildcard Prefix  (word*)
# ══════════════════════════════════════════════════════════════════════════════


class TestWildcardPrefix:
    """ستاره در انتهای کلمه — match کلمات شروع‌شونده با prefix."""

    def test_prefix_soft(self, resources):
        """soft* باید software و هر variant دیگری را بگیرد."""
        result = run_query("soft*", resources)
        sw = set(run_query("software", resources))
        assert sw.issubset(set(result))

    def test_prefix_learn(self, resources):
        """learn* → learning و هر مشتق دیگری."""
        result = run_query("learn*", resources)
        assert set(run_query("learning", resources)).issubset(set(result))

    def test_prefix_crypt(self, resources):
        """crypt* → cryptography, cryptographic, ..."""
        result = run_query("crypt*", resources)
        assert len(result) > 0

    def test_prefix_no_match(self, resources):
        """پیشوندی که هیچ کلمه‌ای با آن شروع نمی‌شود."""
        result = run_query("zzxnonsense*", resources)
        assert result == []


# ══════════════════════════════════════════════════════════════════════════════
# T7 — Wildcard Suffix  (*word)
# ══════════════════════════════════════════════════════════════════════════════


class TestWildcardSuffix:
    """ستاره در ابتدای کلمه — match کلمات ختم‌شونده به suffix."""

    def test_suffix_tems(self, resources):
        """*tems → systems, items, ecosystems — باگ اصلی."""
        result = run_query("*tems", resources)
        assert len(result) > 0

    def test_suffix_tems_and_software(self, resources):
        """*tems & software — کوئری‌ای که قبلاً ۰ نتیجه می‌داد."""
        result = run_query("*tems & software", resources)
        assert result == [1, 6, 32, 37, 41]

    def test_suffix_work(self, resources):
        """*work → network, framework, ... — پسوند رایج."""
        result = run_query("*work", resources)
        net = set(run_query("network", resources))
        assert net.issubset(set(result))

    def test_suffix_and_not(self, resources):
        """*work & !blockchain — ترکیب با NOT."""
        without = set(run_query("*work", resources)) - set(run_query("blockchain", resources))
        result = run_query("*work & !blockchain", resources)
        assert set(result) == without


# ══════════════════════════════════════════════════════════════════════════════
# T8 — Wildcard Infix  (*word*)
# ══════════════════════════════════════════════════════════════════════════════


class TestWildcardInfix:
    """ستاره از هر دو طرف — substring match."""

    def test_infix_rypt(self, resources):
        """*rypt* → encrypt, decrypt, cryptography, ..."""
        result = run_query("*rypt*", resources)
        assert result == [3, 4, 5, 9, 29, 30, 43, 50]

    def test_infix_earn(self, resources):
        """*earn* → learning, ..."""
        result = run_query("*earn*", resources)
        assert len(result) > 0

    def test_infix_and_network(self, resources):
        """(*rypt* & network) & !blockchain — مرکب با infix wildcard."""
        result = run_query("(*rypt* & network) & !blockchain", resources)
        assert result == [3, 4, 9, 29]


# ══════════════════════════════════════════════════════════════════════════════
# T9 — Wildcard دو-طرفه با حروف ابتدا و انتها  (a*b)
# ══════════════════════════════════════════════════════════════════════════════


class TestWildcardBothEnds:
    """ستاره در وسط با prefix و suffix مشخص."""

    def test_ne_k(self, resources):
        """ne*k → network — prefix ne, suffix k."""
        result = run_query("ne*k", resources)
        net = set(run_query("network", resources))
        assert net.issubset(set(result))

    def test_ne_k_and_security(self, resources):
        """ne*k & (security | encryption) — wildcard مرکب."""
        result = run_query("ne*k & (security | encryption)", resources)
        assert result == [3, 4, 9, 29, 37]

    def test_sy_ms(self, resources):
        """sy*ms → systems — کوئری‌ای که از ابتدا کار می‌کرد."""
        result = run_query("sy*ms", resources)
        assert len(result) > 0

    def test_sy_ms_and_software(self, resources):
        """sy*ms & software — ترکیب دو wildcard."""
        result = run_query("sy*ms & software", resources)
        assert result == [1, 6, 32, 37, 41]


# ══════════════════════════════════════════════════════════════════════════════
# T10 — Phrase Query
# ══════════════════════════════════════════════════════════════════════════════


class TestPhraseQuery:
    """جستجوی عبارت — کلمات باید پشت سر هم و به همین ترتیب باشند."""

    def test_phrase_machine_learning(self, resources):
        """ "machine learning" — عبارت رایج در ML docs."""
        result = run_query('"machine learning"', resources)
        assert result == [13, 17, 27, 30, 31, 47]

    def test_phrase_deep_learning(self, resources):
        """ "deep learning" — زیرمجموعهٔ machine learning."""
        result = run_query('"deep learning"', resources)
        assert result == [13, 27]

    def test_phrase_artificial_intelligence(self, resources):
        """ "artificial intelligence" — عبارت سه‌بخشی."""
        result = run_query('"artificial intelligence"', resources)
        assert result == [27, 38, 47]

    def test_phrase_search_engine(self, resources):
        """ "search engine" — باید دقیقاً پشت‌هم باشند."""
        result = run_query('"search engine"', resources)
        assert result == [1]

    def test_phrase_stricter_than_and(self, resources):
        """ "A B" باید زیرمجموعهٔ A & B باشد (ترتیب مهم است)."""
        phrase = set(run_query('"machine learning"', resources))
        boolean = set(run_query("machine & learning", resources))
        assert phrase.issubset(boolean)

    def test_phrase_wrong_order_no_match(self, resources):
        """ "learning machine" با "machine learning" یکی نیست."""
        forward = run_query('"machine learning"', resources)
        backward = run_query('"learning machine"', resources)
        assert forward != backward or backward == []


# ══════════════════════════════════════════════════════════════════════════════
# T11 — Phrase + Wildcard
# ══════════════════════════════════════════════════════════════════════════════


class TestPhraseWithWildcard:
    """Wildcard درون عبارت — کلمهٔ آخر می‌تواند پترن باشد."""

    def test_phrase_deep_learn_wildcard(self, resources):
        """ "deep learn*" → deep learning (و هر مشتق دیگری)."""
        result = run_query('"deep learn*"', resources)
        assert result == [13, 27]

    def test_phrase_neural_net_wildcard(self, resources):
        """ "neural net*" → neural network, neural networks."""
        result = run_query('"neural net*"', resources)
        assert result == [13, 27, 47]

    def test_phrase_wildcard_superset_of_exact(self, resources):
        """ "machine learn*" باید superset "machine learning" باشد."""
        wildcard = set(run_query('"machine learn*"', resources))
        exact = set(run_query('"machine learning"', resources))
        assert exact.issubset(wildcard)

    def test_phrase_artificial_intel_wildcard(self, resources):
        """ "artificial intel*" → artificial intelligence."""
        result = run_query('"artificial intel*"', resources)
        assert set(run_query('"artificial intelligence"', resources)).issubset(set(result))


# ══════════════════════════════════════════════════════════════════════════════
# T12 — Wildcard + Boolean ترکیبی
# ══════════════════════════════════════════════════════════════════════════════


class TestWildcardBoolean:
    """ترکیب wildcard با AND/OR/NOT."""

    def test_prefix_wildcard_and_prefix_wildcard(self, resources):
        """soft* & *work — هر دو wildcard در یک AND."""
        result = run_query("soft* & *work", resources)
        assert result == [1, 25, 29, 37, 41]

    def test_suffix_wildcard_or_exact(self, resources):
        """*tems | blockchain — suffix wildcard با OR."""
        tems = set(run_query("*tems", resources))
        bc = set(run_query("blockchain", resources))
        result = run_query("*tems | blockchain", resources)
        assert set(result) == tems | bc

    def test_soft_or_hard_and_system(self, resources):
        """(soft* | hard*) & system* — OR دو wildcard، AND با wildcard دیگر."""
        result = run_query("(soft* | hard*) & system*", resources)
        assert result == [1, 6, 25, 32, 33, 37, 41, 43]

    def test_wildcard_not(self, resources):
        """crypt* & !network — wildcard با NOT."""
        crypt = set(run_query("crypt*", resources))
        net = set(run_query("network", resources))
        result = run_query("crypt* & !network", resources)
        assert set(result) == crypt - net


# ══════════════════════════════════════════════════════════════════════════════
# T13 — Phrase + Boolean ترکیبی
# ══════════════════════════════════════════════════════════════════════════════


class TestPhraseBoolean:
    """Phrase query در کنار عملگرهای Boolean."""

    def test_phrase_and_not(self, resources):
        """ "machine learn*" & !security — فیلتر با NOT."""
        result = run_query('"machine learn*" & !security', resources)
        assert result == [13, 17, 27, 30, 31, 47]

    def test_phrase_or_phrase(self, resources):
        """ "artificial intel*" | "deep learn*" — OR دو عبارت."""
        result = run_query('"artificial intel*" | "deep learn*"', resources)
        assert result == [13, 27, 38, 47]

    def test_phrase_and_exact(self, resources):
        """ "machine learning" & security — عبارت AND با کلمه."""
        ml = set(run_query('"machine learning"', resources))
        sec = set(run_query("security", resources))
        result = run_query('"machine learning" & security', resources)
        assert set(result) == ml & sec


# ══════════════════════════════════════════════════════════════════════════════
# T14 — کوئری‌های کاملاً مرکب (Full Compound)
# ══════════════════════════════════════════════════════════════════════════════


class TestFullCompound:
    """کوئری‌هایی که تمام feature ها را با هم ترکیب می‌کنند."""

    def test_wildcard_and_phrase_and_not(self, resources):
        """((soft* & *tems) | "search engin*") & !work — کوئری اصلی باگ."""
        result = run_query('((soft* & *tems) | "search engin*") & !work', resources)
        assert result == [6, 15, 17, 32, 37]

    def test_triple_operation(self, resources):
        """(blockchain | quantum) & !network — triple: OR + AND + NOT."""
        result = run_query("(blockchain | quantum) & !network", resources)
        assert result == [15, 30, 43, 45, 50]

    def test_nested_wildcard_compound(self, resources):
        """(*rypt* & network) & !blockchain — nested AND + NOT."""
        result = run_query("(*rypt* & network) & !blockchain", resources)
        assert result == [3, 4, 9, 29]

    def test_phrase_wildcard_boolean_compound(self, resources):
        """("neural net*" | "deep learn*") & !security — عبارات wildcard با NOT."""
        nn = set(run_query('"neural net*"', resources))
        dl = set(run_query('"deep learn*"', resources))
        sec = set(run_query("security", resources))
        result = run_query('("neural net*" | "deep learn*") & !security', resources)
        assert set(result) == (nn | dl) - sec


# ══════════════════════════════════════════════════════════════════════════════
# T15 — Edge Cases و خطاها
# ══════════════════════════════════════════════════════════════════════════════


class TestEdgeCases:
    """موارد مرزی و مدیریت خطای parser."""

    def test_empty_query_raises(self, resources):
        """کوئری خالی باید ValueError بدهد."""
        with pytest.raises(ValueError, match="empty"):
            run_query("", resources)

    def test_incomplete_and_raises(self, resources):
        """'soft* &' بدون operand دوم — باید ValueError بدهد."""
        with pytest.raises(ValueError):
            run_query("soft* &", resources)

    def test_unclosed_phrase_raises(self, resources):
        """عبارت بدون بستن کوتیشن — باید ValueError بدهد."""
        with pytest.raises(ValueError, match="Unclosed"):
            run_query('"machine learning', resources)

    def test_trailing_token_raises(self, resources):
        """پرانتز اضافی در انتها — باید ValueError بدهد."""
        with pytest.raises(ValueError):
            run_query("software)", resources)

    def test_not_nonexistent_returns_all(self, resources):
        """NOT یک کلمهٔ ناموجود = همهٔ ۵۰ سند."""
        result = run_query("!zzxnonsenseword", resources)
        assert len(result) == 50

    def test_and_nonexistent_returns_empty(self, resources):
        """AND با کلمهٔ ناموجود = مجموعه خالی."""
        result = run_query("software & zzxnonsenseword", resources)
        assert result == []

    def test_wildcard_only_star(self, resources):
        """'*' تنها — باید با همه یا هیچ match شود (خطا نداشته باشد)."""
        try:
            result = run_query("*", resources)
            assert isinstance(result, list)
        except ValueError:
            pass  # اگر parser آن را رد کند هم قبول است

    def test_result_always_sorted(self, resources):
        """نتیجه همیشه باید مرتب صعودی باشد — invariant اصلی."""
        queries = [
            "soft*",
            "*tems",
            "*rypt*",
            '"machine learning"',
            "network & security",
            "blockchain | quantum",
            "!retrieval",
        ]
        for q in queries:
            result = run_query(q, resources)
            assert result == sorted(result), f"نتیجهٔ '{q}' مرتب نیست: {result}"

    def test_double_not_identity(self, resources):
        """!!X باید مساوی X باشد."""
        for term in ["software", "network", "blockchain"]:
            original = run_query(term, resources)
            double_not = run_query(f"!!{term}", resources)
            assert original == double_not, f"!!{term} با {term} متفاوت است"

    def test_and_commutativity(self, resources):
        """A & B باید برابر B & A باشد (بدون در نظر گرفتن score)."""
        ab = run_query("network & security", resources)
        ba = run_query("security & network", resources)
        assert ab == ba

    def test_or_commutativity(self, resources):
        """A | B باید برابر B | A باشد."""
        ab = run_query("blockchain | quantum", resources)
        ba = run_query("quantum | blockchain", resources)
        assert ab == ba


# ══════════════════════════════════════════════════════════════════════════════
# T16 — تست‌های یونیت مستقل (Unit Tests)
# تست‌هایی که به داده‌های واقعی corpus نیاز ندارند
# ══════════════════════════════════════════════════════════════════════════════


class TestTokenizer:
    """تست یونیت tokenizer — مستقل از corpus."""

    def test_simple_word_token(self):
        """یک کلمهٔ ساده باید یک توکن WORD تولید کند."""
        stream = TokenStream("hello")
        tok = stream.consume()
        assert tok.type == TokenTypes.WORD
        assert tok.value == "hello"

    def test_and_operator_token(self):
        """کاراکتر & باید توکن AND تولید کند."""
        stream = TokenStream("a & b")
        stream.consume()  # a
        tok = stream.consume()  # &
        assert tok.type == TokenTypes.AND

    def test_or_operator_token(self):
        """کاراکتر | باید توکن OR تولید کند."""
        stream = TokenStream("a | b")
        stream.consume()  # a
        tok = stream.consume()  # |
        assert tok.type == TokenTypes.OR

    def test_not_operator_token(self):
        """کاراکتر ! باید توکن NOT تولید کند."""
        stream = TokenStream("!word")
        tok = stream.consume()
        assert tok.type == TokenTypes.NOT

    def test_phrase_token(self):
        """متن داخل کوتیشن باید توکن PHRASE تولید کند."""
        stream = TokenStream('"hello world"')
        tok = stream.consume()
        assert tok.type == TokenTypes.PHRASE
        assert tok.value == "hello world"

    def test_unclosed_phrase_raises(self):
        """عبارت بدون بستن کوتیشن باید ValueError بدهد."""
        with pytest.raises(ValueError, match="Unclosed"):
            stream = TokenStream('"unclosed')
            while stream.peek():
                stream.consume()

    def test_word_lowercase(self):
        """کلمات باید به lowercase تبدیل شوند."""
        stream = TokenStream("HELLO")
        tok = stream.consume()
        assert tok.value == "hello"

    def test_paren_tokens(self):
        """پرانتزها باید به توکن‌های LPAREN و RPAREN تبدیل شوند."""
        stream = TokenStream("(a)")
        assert stream.consume().type == TokenTypes.LPAREN
        assert stream.consume().type == TokenTypes.WORD
        assert stream.consume().type == TokenTypes.RPAREN

    def test_wildcard_word_preserved(self):
        """ستاره در کلمه باید حفظ شود."""
        stream = TokenStream("soft*")
        tok = stream.consume()
        assert tok.type == TokenTypes.WORD
        assert tok.value == "soft*"


class TestIntersect:
    """تست یونیت تابع intersect — مستقل از corpus."""

    def test_and_common_docs(self):
        """AND باید فقط doc_id های مشترک را برگرداند."""
        t1 = {1: [0], 2: [5], 3: [10]}
        t2 = {2: [3], 3: [8], 4: [1]}
        result = intersect(t1, t2, QueryOps.AND)
        doc_ids = [r.doc_id for r in result]
        assert doc_ids == [2, 3]

    def test_and_no_common(self):
        """AND با هیچ عضو مشترک — باید خالی باشد."""
        t1 = {1: [0], 2: [5]}
        t2 = {3: [3], 4: [8]}
        result = intersect(t1, t2, QueryOps.AND)
        assert result == []

    def test_or_all_docs(self):
        """OR باید همهٔ doc_id ها (از هر دو طرف) را برگرداند."""
        t1 = {1: [0], 2: [5]}
        t2 = {3: [3], 4: [8]}
        result = intersect(t1, t2, QueryOps.OR)
        doc_ids = sorted([r.doc_id for r in result])
        assert doc_ids == [1, 2, 3, 4]

    def test_or_with_overlap(self):
        """OR با عضو مشترک — doc_id مشترک باید یک بار ظاهر شود."""
        t1 = {1: [0], 2: [5]}
        t2 = {2: [3], 3: [8]}
        result = intersect(t1, t2, QueryOps.OR)
        doc_ids = sorted([r.doc_id for r in result])
        assert doc_ids == [1, 2, 3]

    def test_and_empty_inputs(self):
        """AND با ورودی‌های خالی — نتیجه خالی."""
        result = intersect({}, {1: [0]}, QueryOps.AND)
        assert result == []

    def test_positions_preserved_in_and(self):
        """AND باید پوزیشن‌های هر دو term را برای doc_id مشترک حفظ کند."""
        t1 = {1: [2, 5]}
        t2 = {1: [7, 9]}
        result = intersect(t1, t2, QueryOps.AND)
        assert len(result) == 1
        assert result[0].doc_id == 1
        assert result[0].term1_positions == [2, 5]
        assert result[0].term2_positions == [7, 9]


class TestRankDocuments:
    """تست یونیت rank_documents — مستقل از corpus."""

    def test_higher_score_first(self):
        """سند با امتیاز بیشتر باید اول بیاید."""
        tfidf = {
            1: {"python": 0.5, "code": 0.3},
            2: {"python": 1.5, "code": 0.8},
        }
        result = rank_documents([1, 2], ["python", "code"], tfidf)
        assert result[0] == 2  # doc 2 امتیاز بیشتری دارد

    def test_empty_doc_ids(self):
        """لیست خالی باید لیست خالی برگرداند."""
        result = rank_documents([], ["python"], {})
        assert result == []

    def test_missing_term_score_zero(self):
        """اگر term در سند نباشد، سهمش ۰ است."""
        tfidf = {1: {"java": 2.0}, 2: {"python": 3.0}}
        result = rank_documents([1, 2], ["python"], tfidf)
        assert result[0] == 2

    def test_tie_breaking_stable(self):
        """امتیازهای مساوی باید بدون خطا پردازش شوند."""
        tfidf = {1: {"x": 1.0}, 2: {"x": 1.0}}
        result = rank_documents([1, 2], ["x"], tfidf)
        assert set(result) == {1, 2}


class TestKgramIndex:
    """تست یونیت kgram_index — مستقل از corpus."""

    def test_kgram_creates_bigrams(self):
        """تابع kgram_index باید bigram های صحیح ایجاد کند."""
        fake_index = {"hello": {1: [0]}, "world": {2: [0]}}
        result = kgram_index(fake_index)
        # $h باید در نتیجه باشد
        assert "$h" in result
        assert "hello" in result["$h"]

    def test_kgram_dollar_wrapping(self):
        """کلمه باید با $ احاطه شود: $word$."""
        fake_index = {"ab": {1: [0]}}
        result = kgram_index(fake_index)
        # bigram های $a, ab, b$ باید ساخته شوند
        assert "$a" in result
        assert "ab" in result
        assert "b$" in result

    def test_kgram_multiple_terms(self):
        """چند کلمه با bigram مشترک باید در یک کلید جمع شوند."""
        fake_index = {"network": {1: [0]}, "networks": {2: [0]}}
        result = kgram_index(fake_index)
        # $n باید هر دو کلمه را داشته باشد
        assert "network" in result["$n"]
        assert "networks" in result["$n"]
