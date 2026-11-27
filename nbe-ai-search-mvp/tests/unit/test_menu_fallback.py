from shared.document_quality import is_menu_heavy_text
from services.llm_service.llm import LLMService


def test_flattened_navbar_is_menu_heavy():
    text = (
        "اهلا بك | الخروج القوائم الرئيسيه افراد الشركات المشروعات الصغيره بلاتينم عن البنك "
        "الاستدامه سعر الصرف و تحويل العملات افتح حسابك وانت في مكانك الخدمات الذاتيه "
        "الشهادات الاجنبيه الشهادات المحليه شهادات بلادي حسابات التوفير بطاقات الائتمان "
        "القروض الشخصية الاهلي نت الفروع وماكينات الصرف الالي عروض التقسيط و الخصومات "
        "اتصل بنا محليا: 19623 " + ("منتج خدمة " * 40)
    )
    assert is_menu_heavy_text(text) is True


def test_fallback_prefers_the_page_the_query_names():
    """Live bug: "information about AlAhly points" was answered from the
    Al Ahly WhatsApp page — its intro contains "know more information about"
    and its services list mentions Al-Ahly Points — instead of the Al Ahly
    Points page, which was the top-ranked result and the cited source."""
    service = LLMService()
    context = (
        "[1] National Bank of Egypt - Al Ahly Points Now with Al Ahly Points "
        "program, you can earn points through the following: welcome gift points, "
        "points on retail purchases and points on credit card transactions.\n\n"
        "[2] National Bank of Egypt - Al Ahly WhatsApp WhatsApp for business is a "
        "service which enables customers to know more information about NBE products "
        "and services. Services include: Nearest Branch / ATM, Electronic Services, "
        "Credit Cards, Loans, Accounts & Savings Products, Exchange Rates, Merchant "
        "Services, Al-Ahly Points & Offers."
    )
    answer = service._fallback_answer(
        "i need to know information about AlAhly points", context, "en"
    )
    assert answer is not None
    assert "Al Ahly Points program" in answer
    assert "WhatsApp" not in answer


def test_fallback_keeps_retrieval_order_on_equal_evidence():
    """Equal evidence keeps the better-ranked chunk first (context order is the
    retrieval ranking) instead of an arbitrary re-sort."""
    service = LLMService()
    context = (
        "[1] National Bank of Egypt - First Page The mobile app lets you transfer "
        "money and pay bills from your phone.\n\n"
        "[2] National Bank of Egypt - Second Page The mobile app also supports QR payments."
    )
    answer = service._fallback_answer("mobile app", context, "en")
    assert answer is not None
    assert "transfer money" in answer


def test_fallback_answers_english_exchange_rate_query():
    """Live bug: "exchange rates" matched the yield rule's "rate" and then
    demanded a "%" sign, which the exchange-rate table never contains, so the
    English fallback abstained while the Arabic "سعر الصرف" answered."""
    service = LLMService()
    context = (
        "[1] National Bank of Egypt - Exchange Rates And Currency Converter "
        "Exchange rate ( EGP ) Latest Update At : 20 August 2026 13:30:5 "
        "Currency Banknote rate Transfer rate US DOLLAR Buy 50.87 Sell 50.97 "
        "EURO 59.3704 59.6859\n\n"
        "[2] National Bank of Egypt - Current Accounts Open a current account with "
        "no minimum balance."
    )
    answer = service._fallback_answer("exchange rates", context, "en")
    assert answer is not None
    assert "50.87" in answer


def test_fallback_still_requires_percentage_for_yield_query():
    service = LLMService()
    context = "[1] National Bank of Egypt - Saving Certificates 3 Years Minimum amount 1000"
    assert service._fallback_answer("interest rate on certificates", context, "en") is None


def test_fallback_rejects_menu_for_rate_query():
    service = LLMService()
    context = (
        "[1] اهلا بك | الخروج القوائم الرئيسيه افراد الشركات الشهادات المحليه شهادات بلادي "
        "حسابات التوفير بطاقات الائتمان القروض الشخصية الاهلي نت الفروع وماكينات الصرف "
        + ("قائمة منتجات " * 50)
    )
    answer = service._fallback_answer(
        "كم فايده شهادة سنة بالجنيه",
        context,
        "ar",
    )
    assert answer is None
