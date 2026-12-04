"""مولّد تلقائياً — مكتبة conformer لـ APL.

مكتبة conformer للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية conformer، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

CONFORMER_FUNCS = {
    "كونفورمير_كونفورمير_GLU": "conformer.conformer.GLU",
    "كونفورمير_كونفورمير_GLU_فوروارد": "conformer.conformer.GLU.forward",
    "كونفورمير_كونفورمير_اتينتيون": "conformer.conformer.Attention",
    "كونفورمير_كونفورمير_اتينتيون_فوروارد": "conformer.conformer.Attention.forward",
    "كونفورمير_كونفورمير_افتراضي": "conformer.conformer.default",
    "كونفورمير_كونفورمير_بر_نورم": "conformer.conformer.PreNorm",
    "كونفورمير_كونفورمير_بر_نورم_فوروارد": "conformer.conformer.PreNorm.forward",
    "كونفورمير_كونفورمير_ديبث_ويس_كونف_1_د": "conformer.conformer.DepthWiseConv1d",
    "كونفورمير_كونفورمير_ديبث_ويس_كونف_1_د_فوروارد": "conformer.conformer.DepthWiseConv1d.forward",
    "كونفورمير_كونفورمير_سكال": "conformer.conformer.Scale",
    "كونفورمير_كونفورمير_سكال_فوروارد": "conformer.conformer.Scale.forward",
    "كونفورمير_كونفورمير_سويش": "conformer.conformer.Swish",
    "كونفورمير_كونفورمير_سويش_فوروارد": "conformer.conformer.Swish.forward",
    "كونفورمير_كونفورمير_فيد_فوروارد": "conformer.conformer.FeedForward",
    "كونفورمير_كونفورمير_فيد_فوروارد_فوروارد": "conformer.conformer.FeedForward.forward",
    "كونفورمير_كونفورمير_كالك_سام_بادينج": "conformer.conformer.calc_same_padding",
    "كونفورمير_كونفورمير_كونفورمير": "conformer.conformer.Conformer",
    "كونفورمير_كونفورمير_كونفورمير_بلوك": "conformer.conformer.ConformerBlock",
    "كونفورمير_كونفورمير_كونفورمير_بلوك_فوروارد": "conformer.conformer.ConformerBlock.forward",
    "كونفورمير_كونفورمير_كونفورمير_فوروارد": "conformer.conformer.Conformer.forward",
    "كونفورمير_كونفورمير_كونفورمير_كونف_مودول": "conformer.conformer.ConformerConvModule",
    "كونفورمير_كونفورمير_كونفورمير_كونف_مودول_فوروارد": "conformer.conformer.ConformerConvModule.forward",
    "كونفورمير_كونفورمير_يكسيستس": "conformer.conformer.exists",
}

CONFORMER_CONSTS = {
}

IMPORT_MODULES = ['conformer', 'conformer.conformer']
IMPORT_CHECK = r"(?<![\w.])(?:conformer)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

CONFORMER_HELP = [
    "# conformer - مكتبة conformer للغة APL",
]

_CONFORMER_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _conformer_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in CONFORMER_CONSTS:
        return CONFORMER_CONSTS[word]
    if word in CONFORMER_FUNCS:
        return CONFORMER_FUNCS[word] + (open_paren or "")
    return match.group(0)


def CONFORMER_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _CONFORMER_TOKEN.sub(_conformer_replace, text)
