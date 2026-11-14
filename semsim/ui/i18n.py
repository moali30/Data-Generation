"""
semsim.ui.i18n
==============
The bilingual string catalogue and the live language switch.

Design
------
*   One flat ``dict[key] -> (arabic, english)`` table.  Flat beats nested here:
    a missing key is immediately obvious, and the table can be diffed.
*   :func:`tr` never raises.  An unknown key comes back as ``"?key"`` so a typo
    shows up in the interface instead of crashing the dialog that contains it.
*   :class:`Translator` emits ``language_changed`` so every open widget can
    re-label itself without the window being rebuilt.
*   Arabic terminology follows the usage of published Arabic methodology texts:
    the Arabic term first, with the English technical term in parentheses the
    first time it appears in a screen.  Researchers read and cite both.
*   Numbers stay in Western Arabic numerals (0-9) in both languages, because
    that is what SPSS, AMOS and every journal table use.
"""

from __future__ import annotations

import re

from typing import Dict, Iterable, List, Optional, Tuple

try:  # the catalogue is useful headless (reports, CLI) as well
    from PySide6.QtCore import QObject, Signal
    _HAVE_QT = True
except Exception:  # pragma: no cover - headless fallback
    _HAVE_QT = False

    class QObject:  # type: ignore[no-redef]
        def __init__(self, *a, **k) -> None:
            pass

    class Signal:  # type: ignore[no-redef]
        def __init__(self, *a, **k) -> None:
            self._subs: List = []

        def __get__(self, obj, objtype=None):
            return self

        def connect(self, fn) -> None:
            self._subs.append(fn)

        def emit(self, *a) -> None:
            for fn in list(self._subs):
                fn(*a)


ARABIC = "ar"
ENGLISH = "en"
LANGUAGES: Tuple[str, str] = (ARABIC, ENGLISH)

LANGUAGE_NAMES = {ARABIC: "العربية", ENGLISH: "English"}


# --------------------------------------------------------------------------- #
# The catalogue:  key -> (Arabic, English)
# --------------------------------------------------------------------------- #

STRINGS: Dict[str, Tuple[str, str]] = {

    # ---- application chrome ------------------------------------------- #
    "app.title": ("محرك محاكاة بيانات النمذجة بالمعادلات البنائية",
                  "SEM Data Simulation Engine"),
    "app.short_title": ("محاكي بيانات SEM", "SEM Simulator"),
    "app.tagline": (
        "مختبر افتراضي لتوليد بيانات تحاكي استجابات البشر الحقيقية",
        "A virtual laboratory for data that behaves like real human responses"),

    # ---- menus -------------------------------------------------------- #
    "menu.file": ("ملف", "File"),
    "menu.file.new": ("مشروع جديد", "New project"),
    "menu.file.open": ("فتح مشروع…", "Open project…"),
    "menu.file.save": ("حفظ", "Save"),
    "menu.file.save_as": ("حفظ باسم…", "Save as…"),
    "menu.file.recent": ("المشاريع الأخيرة", "Recent projects"),
    "menu.file.recent.empty": ("لا توجد مشاريع حديثة", "No recent projects"),
    "menu.file.export": ("تصدير البيانات…", "Export data…"),
    "menu.file.ai": ("قالب الذكاء الاصطناعي", "AI template"),
    "menu.file.ai.save": ("حفظ القالب لإرساله إلى الذكاء الاصطناعي…",
                          "Save the template for an AI assistant…"),
    "menu.file.ai.copy": ("نسخ القالب", "Copy the template"),
    "menu.file.ai.import_file": ("استيراد قالب معبّأ من ملف…",
                                 "Import a filled template from a file…"),
    "menu.file.ai.import_paste": ("استيراد قالب معبّأ من الحافظة",
                                  "Import a filled template from the clipboard"),
    "ai.saved_help": (
        "تم حفظ القالب في:\n{path}\n\n"
        "1. أرسل الملف إلى مساعد الذكاء الاصطناعي.\n"
        "2. اشرح له البيانات التي تحتاجها بالضبط.\n"
        "3. استورد ما يرجعه من قائمة ملف ← قالب الذكاء الاصطناعي.",
        "The template was saved to:\n{path}\n\n"
        "1. Send the file to an AI assistant.\n"
        "2. Explain exactly what data you need.\n"
        "3. Import its answer from File → AI template."),
    "ai.clipboard_empty": ("الحافظة فارغة. انسخ رد مساعد الذكاء الاصطناعي أولًا.",
                           "The clipboard is empty. Copy the assistant's answer first."),
    "ai.problems_title": ("تعذّر استيراد القالب", "The template could not be imported"),
    "ai.problems_intro": (
        "النموذج الحالي لم يتغير. انسخ هذه المشكلات وأرسلها إلى مساعد الذكاء "
        "الاصطناعي ليصححها.",
        "Your current model is unchanged. Copy these problems and send them to "
        "the assistant to correct."),
    "ai.warnings_title": ("ملاحظات على القالب", "Notes on the template"),
    "ai.warnings_intro": (
        "تم استيراد النموذج. راجع هذه الملاحظات.",
        "The model was imported. Review these notes."),
    "ai.copy_problems": ("نسخ للذكاء الاصطناعي", "Copy for the assistant"),
    "ai.copied": ("تم النسخ", "Copied"),
    "ai.close": ("إغلاق", "Close"),
    "status.ai_copied": ("تم نسخ القالب", "Template copied"),
    "status.ai_imported": ("تم استيراد القالب المعبّأ", "Filled template imported"),
    "menu.file.exit": ("إغلاق", "Exit"),
    "menu.model": ("النموذج", "Model"),
    "menu.model.validate": ("فحص النموذج", "Validate model"),
    "menu.model.example": ("تحميل نموذج مثال", "Load example model"),
    "menu.model.clear": ("تفريغ النموذج", "Clear model"),
    "menu.run": ("تشغيل", "Run"),
    "menu.run.simulate": ("توليد البيانات", "Generate data"),
    "menu.run.estimate": ("تقدير النموذج", "Estimate model"),
    "menu.run.full": ("محاكاة ومعايرة كاملة", "Full simulation and calibration"),
    "menu.run.cancel": ("إيقاف", "Stop"),
    "menu.view": ("عرض", "View"),
    "menu.view.language": ("اللغة", "Language"),
    "menu.view.theme": ("المظهر", "Theme"),
    "menu.view.theme.light": ("فاتح", "Light"),
    "menu.view.theme.dark": ("داكن", "Dark"),
    "menu.help": ("مساعدة", "Help"),
    "menu.help.guide": ("دليل الاستخدام", "User guide"),
    "menu.help.methods": ("المراجع المنهجية", "Methodological references"),
    "menu.help.about": ("عن البرنامج", "About"),

    # ---- the six stages ----------------------------------------------- #
    "stage.1.title": ("بناء مواصفات النموذج", "Model specification"),
    "stage.1.subtitle": ("تعريف المتغيرات الكامنة وأبعادها وأسئلتها والعلاقات بينها",
                         "Define constructs, dimensions and items"),
    "stage.2.title": ("محاكاة تعقيدات الواقع", "Complex realities"),
    "stage.2.subtitle": ("التحميلات المتقاطعة وتغاير الأخطاء وتحيز الطريقة المشتركة",
                         "Cross-loadings, correlated errors, method bias"),
    "stage.3.title": ("توليد البيانات والتوزيعات", "Distributions and generation"),
    "stage.3.subtitle": ("عتبات ليكرت والالتواء والتفلطح وحقن الضوضاء",
                         "Likert thresholds, skewness, kurtosis, noise"),
    "stage.4.title": ("تحليل القوة وحجم العينة", "Power and sample size"),
    "stage.4.subtitle": ("تحديد حجم العينة الذي يحتاجه نموذجك فعلًا",
                         "Determine the N your model actually needs"),
    "stage.5.title": ("معايرة الدلالة وجودة التوفيق",
                      "Significance and fit targeting"),
    "stage.5.subtitle": ("توجيه كل مسار ومؤشرات التوفيق نحو النتيجة المطلوبة",
                         "Aim each path and the global fit at a chosen outcome"),
    "stage.6.title": ("التقييم واستخراج المؤشرات", "Validation and output"),
    "stage.6.subtitle": ("الثبات والصدق وجودة توفيق النموذج",
                         "Reliability, validity and model fit"),

    # ---- stage 1: measurement model ----------------------------------- #
    "m.constructs": ("المتغيرات الكامنة", "Latent variables"),
    "m.construct": ("المتغير الكامن", "Latent variable"),
    "m.add_construct": ("إضافة متغير كامن", "Add latent variable"),
    "m.add_second_order": ("إضافة متغير من الدرجة الثانية",
                           "Add second-order construct"),
    "m.duplicate": ("تكرار", "Duplicate"),
    "m.remove": ("حذف", "Remove"),
    "m.move_up": ("تحريك لأعلى", "Move up"),
    "m.move_down": ("تحريك لأسفل", "Move down"),
    "m.name": ("الاسم المختصر", "Short name"),
    "m.name.hint": ("يُستخدم كاسم العمود في البيانات المصدَّرة (حروف إنجليزية)",
                    "Used as the column name in the exported dataset"),
    "m.label_ar": ("التسمية بالعربية", "Arabic label"),
    "m.label_en": ("التسمية بالإنجليزية", "English label"),
    "m.role": ("الدور في النموذج", "Role in the model"),
    "m.order": ("رتبة المتغير", "Construct order"),
    "m.order.first": ("الدرجة الأولى — الأسئلة تُحمَّل عليه مباشرة",
                      "First-order — items load directly"),
    "m.order.second": ("الدرجة الثانية — يتكوّن من أبعاد",
                       "Second-order — built from dimensions"),
    "m.dimensions": ("الأبعاد", "Dimensions"),
    "m.dimension": ("البعد", "Dimension"),
    "m.add_dimension": ("إضافة بُعد", "Add dimension"),
    "m.n_dimensions": ("عدد الأبعاد", "Number of dimensions"),
    "m.items": ("الأسئلة (المؤشرات)", "Items (indicators)"),
    "m.item": ("السؤال", "Item"),
    "m.add_item": ("إضافة سؤال", "Add item"),
    "m.n_items": ("عدد الأسئلة", "Number of items"),
    "m.items_per_dimension": ("عدد الأسئلة لكل بُعد", "Items per dimension"),
    "m.loading": ("التشبع", "Loading"),
    "m.loading.full": ("التشبع المعياري (Standardized Loading)",
                       "Standardised loading"),
    "m.loading.hint": (
        "قيمة من 0 إلى 1. المعيار المقبول ≥ 0.70؛ وما دون 0.50 يُحذف عادةً.",
        "0 to 1. Convention: ≥ 0.70 is good, below 0.50 is usually dropped."),
    "m.second_order_loading": ("تشبع البعد على المتغير",
                               "Loading on the second-order construct"),
    "m.reverse_coded": ("سؤال معكوس الصياغة", "Reverse-worded item"),
    "m.extra_error": ("خطأ قياس إضافي", "Extra measurement error"),
    "m.uniform_loadings": ("توحيد التشبعات", "Set all loadings"),
    "m.vary_loadings": ("تنويع التشبعات عشوائيًا", "Vary loadings randomly"),
    "m.empty_hint": ("اضغط «إضافة متغير كامن» بالأعلى لبدء بناء النموذج",
                     "Press “Add latent variable” above to start the model"),

    "role.independent": ("مستقل", "Independent"),
    "role.dependent": ("تابع", "Dependent"),
    "role.mediator": ("وسيط", "Mediator"),
    "role.moderator": ("معدِّل", "Moderator"),
    "role.control": ("ضابط", "Control"),
    "dem.tab": ("الديموغرافيا والمتغيرات الضابطة", "Demographics and controls"),
    "dem.explain": (
        "حدّد خصائص العينة (العمر، النوع، التعليم...)، وفئات كل متغير ونسبها، "
        "ودور كل متغير في التحليل. المتغير الضابط وحده هو الذي يدخل النموذج "
        "الهيكلي بمسارات تتحكم في حجم أثرها ومعنويتها.",
        "Define the sample's characteristics (age, gender, education...), each "
        "variable's categories and shares, and its role in the analysis. Only a "
        "control variable enters the structural model, through paths whose size "
        "and significance you set."),
    "dem.settings": ("طريقة سحب العينة", "Sampling scheme"),
    "dem.quota_exact": ("الالتزام بالحصص بدقة", "Fill exact quotas"),
    "dem.quota_exact.on": (
        "كل فئة تحصل على نسبتها بالضبط (عينة حصصية): 60% من 300 تعني 180 حالة.",
        "Each category gets exactly its share (quota sampling): 60% of 300 means "
        "180 cases."),
    "dem.quota_exact.off": (
        "سحب عشوائي موزون: كل مستجيب يُسحب بالأوزان المحددة، فتتفاوت النسب "
        "المحققة قليلًا من عينة لأخرى.",
        "Weighted random sampling: each respondent is drawn with the given "
        "weights, so the achieved shares vary a little from sample to sample."),
    "dem.add": ("إضافة متغير", "Add variable"),
    "dem.add_template": ("إضافة من القالب", "Add from template"),
    "dem.empty": ("لم تُضف متغيرات ديموغرافية بعد. البيانات ستضم إجابات الأسئلة فقط.",
                  "No demographic variables yet. The data will hold the question "
                  "responses only."),
    "dem.tpl.gender": ("النوع", "Gender"),
    "dem.tpl.age": ("العمر", "Age"),
    "dem.tpl.education": ("المستوى التعليمي", "Education level"),
    "dem.tpl.job": ("المسمى الوظيفي", "Job title"),
    "dem.tpl.experience": ("الخبرة", "Experience"),
    "dem.tpl.sector": ("القطاع", "Sector"),
    "dem.variable": ("المتغير", "Variable"),
    "dem.variable_n": ("متغير {n}", "Variable {n}"),
    "dem.category": ("الفئة", "Category"),
    "dem.category_n": ("فئة {n}", "Category {n}"),
    "dem.label": ("التسمية", "Label"),
    "dem.kind": ("مستوى القياس", "Level"),
    "dem.role": ("الدور", "Role"),
    "dem.percent": ("النسبة", "Share"),
    "dem.term": ("المتغير أو الفئة", "Variable or category"),
    "dem.term_vs": ("{name}: {category} مقابل {reference}",
                    "{name}: {category} vs {reference}"),
    "dkind.nominal": ("اسمي", "Nominal"),
    "dkind.ordinal": ("رتبي", "Ordinal"),
    "drole.descriptive": ("وصف إحصائي", "Descriptive"),
    "drole.control": ("متغير ضابط", "Control"),
    "drole.comparison": ("اختبار فروق", "Group comparison"),
    "drole.mga": ("تحليل متعدد المجموعات", "Multi-group analysis"),
    "dem.role_hint.descriptive": (
        "يظهر في جدول التكرارات فقط، ولا يدخل النموذج.",
        "Appears in the frequency table only and stays out of the model."),
    "dem.role_hint.control": (
        "يدخل النموذج الهيكلي بالمسارات التي تحددها أدناه، فيُعزل أثره عن "
        "العلاقات الأساسية.",
        "Enters the structural model through the paths you set below, isolating "
        "its effect from the main relationships."),
    "dem.role_hint.comparison": (
        "يُختبر الفرق بين فئاته على كل متغير كامن: اختبار t لفئتين، وتحليل "
        "التباين لثلاث فئات فأكثر. حدّد أدناه الفروق التي تريد أن تظهر.",
        "Its categories are compared on every construct: a t-test for two groups, "
        "ANOVA for three or more. Set below the differences you want to see."),
    "dem.role_hint.mga": (
        "يُقدَّر النموذج على كل فئة، ويُختبر ثبات التشبعات والمسارات عبر الفئات.",
        "The model is fitted in each category, and the loadings and paths are "
        "tested for equality across them."),
    "dem.add_category": ("إضافة فئة", "Add category"),
    "dem.no_categories": ("لا توجد فئات", "No categories"),
    "dem.equal": ("توزيع متساوٍ", "Divide equally"),
    "dem.total_ok": ("المجموع: {total}%", "Total: {total}%"),
    "dem.total_bad": ("المجموع: {total}% ويجب أن يكون 100%",
                      "Total: {total}%; it must be 100%"),
    "dem.block.max_categories": ("وصلت للحد الأقصى من الفئات",
                                 "Maximum number of categories reached"),
    "dem.block.min_categories": ("المتغير يحتاج إلى فئتين على الأقل",
                                 "A variable needs at least two categories"),
    "dem.control_paths": ("مسارات المتغير الضابط", "Control paths"),
    "dem.add_control_path": ("إضافة مسار ضابط", "Add control path"),
    "dem.no_control_paths": ("لا توجد مسارات بعد، فلن يؤثر هذا المتغير في النموذج",
                             "No paths yet, so this variable has no effect on the model"),
    "dem.block.no_target": ("أضف مسارًا هيكليًا أولًا حتى يوجد متغير تابع",
                            "Add a structural path first so a dependent construct exists"),
    "dem.block.all_controls": ("كل المسارات الممكنة لهذا المتغير مضافة",
                               "Every possible path of this variable is already added"),
    "dem.differences": ("الفروق بين الفئات", "Group differences"),
    "dem.diff.hint": (
        "يُوزَّع المستجيبون على الفئات حسب إجاباتهم، فتظهر الفروق في اختبار t "
        "وتحليل التباين دون أن تتغير الإجابات أو نتائج النموذج. الحجم هو d "
        "لكوهين لفئتين، ومربع إيتا لثلاث فئات فأكثر. المتغيرات التي لا فرق لها "
        "هنا تختلف بقدر ارتباطها بالمتغيرات التي لها فرق.",
        "Respondents are placed in groups according to their answers, so the "
        "differences show in the t-test and ANOVA while the answers and the "
        "model results stay the same. The size is Cohen's d for two groups and "
        "eta squared for three or more. Constructs not listed here differ only "
        "as far as they correlate with those that are."),
    "dem.add_difference": ("إضافة فرق", "Add difference"),
    "dem.no_differences": (
        "لا توجد فروق بعد، فستختلف الفئات بالصدفة فقط وتكون الاختبارات غير "
        "دالة غالبًا",
        "No differences yet, so the groups differ only by chance and the tests "
        "will mostly be non-significant"),
    "dem.diff.size": ("حجم الفرق", "Size"),
    "dem.diff.value_d": ("قيمة d", "d value"),
    "dem.diff.value_eta": ("مربع إيتا", "Eta squared"),
    "dem.diff.direction": ("الفئة الأعلى", "Highest group"),
    "dem.diff.highest": ("الأعلى: {category}", "Highest: {category}"),
    "gdir.ascending": ("الفئة الأخيرة أعلى", "Last category highest"),
    "gdir.descending": ("الفئة الأولى أعلى", "First category highest"),
    "geffect.none": ("لا يوجد فرق", "None"),
    "geffect.small": ("صغير", "Small"),
    "geffect.medium": ("متوسط", "Medium"),
    "geffect.large": ("كبير", "Large"),
    "geffect.custom": ("مخصّص", "Custom"),
    "dem.block.no_construct": ("أضف متغيرًا كامنًا أولًا",
                               "Add a construct first"),
    "dem.block.all_differences": ("لكل متغير كامن فرق بالفعل",
                                  "Every construct already has a difference"),
    "dem.associations_card": ("الارتباط بين المتغيرات الديموغرافية",
                              "Associations between demographic variables"),
    "dem.assoc.hint": (
        "في العينات الحقيقية تسير بعض الخصائص معًا: الأكبر سنًا أكثر خبرة، "
        "وأصحاب الدراسات العليا في مناصب أعلى. اربط المتغيرين هنا فيظهر "
        "الارتباط في اختبار كاي تربيع. القوة هي معامل كرامر V، والاتجاه يحدد "
        "أي فئات تجتمع معًا حسب ترتيبها في القائمة. المتغيرات غير المربوطة "
        "مباشرة ترتبط بقدر ما تفرضه الروابط الأخرى.",
        "In real samples some characteristics go together: older respondents "
        "have more experience, postgraduates hold more senior posts. Link two "
        "variables here and the chi-square test shows it. The strength is "
        "Cramér's V, and the direction says which categories go together, by "
        "their order in the lists. Variables not linked directly go together "
        "only as far as the other links imply."),
    "dem.add_association": ("إضافة ارتباط", "Add association"),
    "dem.no_associations": (
        "لا توجد ارتباطات، فكل متغير ديموغرافي مستقل عن الآخر",
        "No associations, so every demographic variable is independent of "
        "the others"),
    "dem.assoc.first": ("المتغير الأول", "First variable"),
    "dem.assoc.second": ("المتغير الثاني", "Second variable"),
    "dem.assoc.strength": ("قوة الارتباط", "Strength"),
    "dem.assoc.value": ("قيمة V", "V value"),
    "dem.assoc.direction": ("ما يجتمع معًا", "What goes together"),
    "dem.assoc.together": ("{a} مع {b}", "{a} with {b}"),
    "dem.block.two_variables": ("أضف متغيرين ديموغرافيين على الأقل",
                                "Add at least two demographic variables"),
    "dem.rules_card": ("تركيبات الفئات المستحيلة أو النادرة",
                       "Impossible or rare combinations of categories"),
    "dem.rule.hint": (
        "بعض التركيبات لا تحدث في الواقع: لا يوجد من هو أقل من 20 سنة ويحمل "
        "الدكتوراه، ولا موظف سفارة في سن المراهقة، ومن لم يسافر نادرًا ما "
        "احتاج سفارة في الخارج. اختر فئات من متغير وفئات من آخر، وحدد هل "
        "كل تركيبة بينها مستحيلة أو نادرة (سدس ما تعطيه الصدفة تقريبًا) أو "
        "شائعة (ثلاثة أضعافه). يحتفظ كل متغير بنِسبه، وتذهب الحالات إلى "
        "التركيبات الممكنة، ويظهر ذلك في اختبار كاي تربيع.",
        "Some combinations do not happen in real life: nobody under 20 holds "
        "a doctorate, no teenager works at an embassy, and people who never "
        "travelled rarely needed an embassy abroad. Choose categories of one "
        "variable and of another, and say whether every combination of them "
        "is impossible, rare (about a sixth of what chance gives) or common "
        "(about three times). Each variable keeps its shares, the cases go "
        "to the combinations still open, and the chi-square test shows it."),
    "dem.add_rule": ("إضافة قاعدة", "Add rule"),
    "dem.no_rules": (
        "لا توجد قواعد، فكل تركيبة من الفئات ممكنة بقدر نِسبها",
        "No rules, so every combination of categories is as likely as its "
        "shares make it"),
    "dem.rule.first": ("المتغير الأول", "First variable"),
    "dem.rule.first_categories": ("فئاته", "Its categories"),
    "dem.rule.second": ("المتغير الثاني", "Second variable"),
    "dem.rule.second_categories": ("فئاته", "Its categories"),
    "dem.rule.kind": ("التركيبة", "Combination"),
    "dem.rule.choose": ("اختر الفئات", "Choose categories"),
    "rkind.impossible": ("مستحيلة", "Impossible"),
    "rkind.rare": ("نادرة", "Rare"),
    "rkind.common": ("شائعة", "Common"),
    "dem.block.all_associations": ("كل الأزواج الممكنة مربوطة بالفعل",
                                   "Every possible pair is already linked"),
    "adir.positive": ("الفئات الأخيرة معًا", "Last categories together"),
    "adir.negative": ("أخيرة الأول مع أولى الثاني",
                      "Last of the first with first of the second"),
    "astrength.none": ("لا يوجد ارتباط", "None"),
    "astrength.weak": ("ضعيف", "Weak"),
    "astrength.moderate": ("متوسط", "Moderate"),
    "astrength.strong": ("قوي", "Strong"),
    "astrength.custom": ("مخصّص", "Custom"),
    "dem.associations": ("الارتباط بين المتغيرات الديموغرافية (كاي تربيع)",
                         "Associations between demographics (chi-square)"),
    "dem.h.variable_a": ("المتغير الأول", "First variable"),
    "dem.h.variable_b": ("المتغير الثاني", "Second variable"),
    "dem.h.cramers_v": ("V كرامر", "Cramér's V"),
    "dem.frequencies": ("التكرارات: النسبة المطلوبة والمحققة",
                        "Frequencies: requested and achieved"),
    "dem.comparisons": ("اختبارات الفروق", "Group comparisons"),
    "dem.invariance": ("ثبات النموذج عبر المجموعات", "Multi-group invariance"),
    "dem.group_paths": ("المسارات في كل مجموعة", "Paths in each group"),
    "dem.none": ("لا توجد متغيرات ديموغرافية في هذه البيانات.",
                 "This dataset has no demographic variables."),
    "dem.h.category": ("الفئة", "Category"),
    "dem.h.role": ("الدور", "Role"),
    "dem.h.target": ("المطلوب %", "Target %"),
    "dem.h.achieved": ("المحقق %", "Achieved %"),
    "dem.h.difference": ("الفرق", "Difference"),
    "dem.h.test": ("الاختبار", "Test"),
    "dem.h.statistic": ("الإحصاءة", "Statistic"),
    "dem.h.df1": ("د.ح 1", "df1"),
    "dem.h.df2": ("د.ح 2", "df2"),
    "dem.h.effect": ("حجم الأثر", "Effect size"),
    "dem.h.effect_kind": ("نوع الأثر", "Effect measure"),
    "dem.h.means": ("المتوسطات", "Means"),
    "dem.h.significant": ("دال", "Significant"),
    "dem.h.model": ("النموذج", "Model"),
    "dem.h.chi2": ("χ²", "χ²"),
    "dem.h.cfi": ("CFI", "CFI"),
    "dem.h.rmsea": ("RMSEA", "RMSEA"),
    "dem.h.delta_chi2": ("Δχ²", "Δχ²"),
    "dem.h.delta_df": ("Δد.ح", "Δdf"),
    "dem.h.delta_p": ("p للفرق", "Δ p"),
    "dem.h.delta_cfi": ("ΔCFI", "ΔCFI"),
    "dem.h.invariant": ("ثابت", "Invariant"),
    "dem.h.impossible_n": ("تركيبات مستحيلة", "Impossible combinations"),
    "dem.h.group": ("المجموعة", "Group"),
    "dem.test.welch_t": ("اختبار t (ويلش)", "Welch's t-test"),
    "dem.test.anova_f": ("تحليل التباين F", "ANOVA F"),
    "dem.kind.cohen_d": ("كوهين d", "Cohen's d"),
    "dem.kind.eta_squared": ("مربع إيتا", "Eta squared"),
    "dem.yes": ("نعم", "Yes"),
    "dem.no": ("لا", "No"),

    # ---- stage 1: structural model ------------------------------------ #
    "s.structural": ("النموذج الهيكلي", "Structural model"),
    "s.paths": ("المسارات", "Paths"),
    "s.path": ("المسار", "Path"),
    "s.add_path": ("إضافة مسار", "Add path"),
    "s.source": ("المصدر", "From"),
    "s.target": ("الهدف", "To"),
    "s.effect_size": ("قوة التأثير", "Effect size"),
    "s.coefficient": ("معامل المسار", "Path coefficient"),
    "s.coefficient.full": ("المعامل المعياري β", "Standardised coefficient β"),
    "s.significant": ("مستهدف أن يكون دالًا", "Target as significant"),
    "s.not_significant": ("مستهدف أن يكون غير دال", "Target as non-significant"),
    "s.latent_cov": ("التغاير بين المتغيرات المستقلة",
                     "Covariances among exogenous constructs"),
    "s.add_latent_cov": ("إضافة تغاير", "Add covariance"),
    "s.correlation": ("الارتباط", "Correlation"),
    "s.interactions": ("التأثيرات التفاعلية (التعديل)",
                       "Interaction (moderation) effects"),
    "s.add_interaction": ("إضافة تفاعل", "Add interaction"),
    "s.predictor": ("المتغير المستقل", "Predictor"),
    "s.moderator": ("المتغير المعدِّل", "Moderator"),
    "s.indirect": ("التأثيرات غير المباشرة (الوساطة)",
                   "Indirect (mediation) effects"),
    "s.add_indirect": ("إضافة مسار وساطة", "Add mediation chain"),
    "s.chain": ("سلسلة الوساطة", "Mediation chain"),
    "s.diagram": ("مخطط المسار", "Path diagram"),
    "s.auto_layout": ("ترتيب تلقائي", "Auto layout"),
    "s.diagram.show_items": ("إظهار الأسئلة", "Show items"),
    "s.diagram.mirror": ("اتجاه المخطط من اليمين لليسار",
                         "Right-to-left diagram flow"),
    "s.diagram.fit": ("ملء الشاشة", "Fit to view"),
    "s.diagram.export": ("تصدير المخطط صورة", "Export diagram as image"),
    "s.diagram.empty": ("لا يوجد متغيرات كامنة لعرضها بعد",
                        "No latent variables to draw yet"),
    "s.diagram.legend": ("مفتاح الرسم", "Legend"),
    "s.diagram.lg.path": ("مسار مباشر (أثر مستهدف دال)",
                          "Direct path (targeted significant)"),
    "s.diagram.lg.null": ("مسار مستهدف غير دال", "Path targeted non-significant"),
    "s.diagram.lg.moderation": ("أثر تعديل على العلاقة", "Moderation of a path"),
    "s.diagram.lg.main": ("الأثر المباشر للمعدِّل", "Moderator main effect"),
    "s.diagram.lg.covariance": ("ارتباط بين متغيرين مستقلين",
                                "Correlation between exogenous constructs"),
    "s.diagram.saved": ("تم حفظ صورة المخطط", "Diagram image saved"),
    "s.diagram.save_failed": ("تعذّر حفظ الصورة في هذا المكان",
                              "The image could not be saved there"),

    "s.paths.empty": ("لا توجد مسارات بعد", "No paths yet"),
    "s.latent_cov.empty": ("لا توجد تغايرات بعد", "No covariances yet"),
    "s.interactions.empty": ("لا توجد تفاعلات بعد", "No interactions yet"),
    "s.indirect.empty": ("لا توجد سلاسل وساطة بعد", "No mediation chains yet"),
    "s.block.two_constructs": ("أضف متغيرين كامنين على الأقل أولًا",
                               "Add at least two latent variables first"),
    "s.block.all_paths": ("كل المسارات الممكنة بين المتغيرات مضافة بالفعل",
                          "Every possible path is already in the model"),
    "s.block.two_exogenous": (
        "التغاير يحتاج متغيرين مستقلين على الأقل (متغيرين لا تدخل إليهما مسارات)",
        "A covariance needs at least two exogenous constructs "
        "(constructs with no incoming path)"),
    "s.block.all_covariances": ("كل التغايرات الممكنة مضافة بالفعل",
                                "Every possible covariance is already added"),
    "s.block.three_constructs": ("التفاعل يحتاج ثلاثة متغيرات كامنة على الأقل",
                                 "An interaction needs at least three latent variables"),
    "s.block.all_interactions": ("كل التفاعلات الممكنة مضافة بالفعل",
                                 "Every possible interaction is already added"),
    "s.block.no_chain": ("الوساطة تحتاج مسارين متتاليين: من X إلى M ومن M إلى Y. أضفهما أولًا",
                         "Mediation needs two consecutive paths (X to M and M to Y). Add them first"),
    "s.block.all_chains": ("كل سلاسل الوساطة الموجودة في النموذج مضافة بالفعل",
                           "Every mediation chain in the model is already added"),

    "effect.none": ("لا يوجد تأثير", "None"),
    "effect.trivial": ("ضئيل جدًا", "Trivial"),
    "effect.weak": ("ضعيف", "Weak"),
    "effect.medium": ("متوسط", "Medium"),
    "effect.strong": ("قوي", "Strong"),
    "effect.very_strong": ("قوي جدًا", "Very strong"),
    "effect.custom": ("مخصّص", "Custom"),

    # ---- stage 2: complex realities ----------------------------------- #
    "x.cross_loadings": ("التأثيرات المتقاطعة", "Cross-loadings"),
    "x.cross_loadings.explain": (
        "تحميل سؤال واحد على أكثر من متغير كامن — يحاكي الواقع حيث قد يقيس "
        "السؤال أكثر من سمة، ويتيح دراسة أثر ذلك على الصدق التمايزي.",
        "One item loading on more than one construct. This mimics real "
        "questionnaires, where a single question can tap more than one trait, "
        "and lets you study the effect on discriminant validity."),
    "x.add_cross_loading": ("إضافة تحميل متقاطع", "Add cross-loading"),
    "x.on_factor": ("على المتغير", "On construct"),
    "x.auto_policy": ("توليد تلقائي للتحميلات المتقاطعة",
                      "Auto-generate cross-loadings"),
    "x.proportion_items": ("نسبة الأسئلة المتأثرة", "Share of affected items"),
    "x.magnitude_range": ("مدى الحجم", "Magnitude range"),
    "x.across_only": ("بين المتغيرات المختلفة فقط",
                      "Across different constructs only"),
    "x.allow_negative": ("السماح بتحميلات سالبة", "Allow negative loadings"),
    "x.max_per_item": ("أقصى عدد لكل سؤال", "Maximum per item"),

    "x.error_cov": ("التغاير بين الأخطاء", "Error covariances"),
    "x.error_cov.explain": (
        "ربط أخطاء القياس بين أسئلة محددة — يحاكي أثر طريقة القياس المشتركة "
        "(Common Method Bias) أو تشابه صياغة الأسئلة.",
        "Linking the measurement errors of specific items. This reproduces "
        "common method bias, or simply two questions worded alike."),
    "x.add_error_cov": ("إضافة تغاير بين خطأين", "Add error covariance"),
    "x.item_a": ("السؤال الأول", "First item"),
    "x.item_b": ("السؤال الثاني", "Second item"),
    "x.reason": ("السبب", "Reason"),
    "x.cmb": ("عامل طريقة القياس المشترك", "Common method factor"),
    "x.cmb.explain": (
        "عامل كامن غير مقيس يُحمَّل على كل الأسئلة، يحاكي تحيّز الأداة الواحدة "
        "والمصدر الواحد في الاستبيانات الذاتية.",
        "An unmeasured latent factor loading on every item: the single-source, "
        "single-instrument bias of self-report questionnaires."),
    "x.cmb_loading": ("تشبع عامل الطريقة", "Method factor loading"),
    "x.cmb_all_items": ("يشمل كل الأسئلة", "Applies to all items"),

    # ---- stage 3: distributions --------------------------------------- #
    "d.scale": ("مقياس الاستجابة", "Response scale"),
    "d.scale_kind": ("نوع المقياس", "Scale type"),
    "d.scale.continuous": ("متصل", "Continuous"),
    "d.scale.likert": ("ليكرت (فئوي مرتب)", "Likert (ordinal)"),
    "d.n_categories": ("عدد الفئات", "Number of categories"),
    "d.response_style": ("شكل توزيع الاستجابة", "Response distribution shape"),
    "d.thresholds": ("العتبات", "Thresholds"),
    "d.thresholds.explain": (
        "يستخدم البرنامج نماذج العتبات (Threshold Models) لتحويل المتغير الكامن "
        "المتصل إلى استجابة فئوية، بدلًا من التقريب البسيط الذي يشوّه التوزيع.",
        "The engine uses threshold models to turn the continuous latent "
        "response into a category, instead of naive rounding, which distorts "
        "the distribution."),
    "d.proportions": ("نسب الفئات", "Category proportions"),
    "d.min_label": ("تسمية أدنى فئة", "Lowest category label"),
    "d.max_label": ("تسمية أعلى فئة", "Highest category label"),
    "d.mean": ("المتوسط", "Mean"),
    "d.sd": ("الانحراف المعياري", "Standard deviation"),

    "style.symmetric": ("متماثل (طبيعي)", "Symmetric (normal)"),
    "style.uniform": ("منتظم", "Uniform"),
    "style.positive_skew": ("التواء موجب (تجمّع في الفئات المنخفضة)",
                            "Positive skew (floor effect)"),
    "style.negative_skew": ("التواء سالب (تجمّع في الفئات المرتفعة)",
                            "Negative skew (ceiling effect)"),
    "style.extreme_positive": ("التواء موجب شديد", "Extreme positive skew"),
    "style.extreme_negative": ("التواء سالب شديد", "Extreme negative skew"),
    "style.bimodal": ("ثنائي المنوال (رأي مستقطب)", "Bimodal (polarised)"),
    "style.custom": ("مخصّص", "Custom"),

    "d.nonnormality": ("الالتواء والتفلطح", "Skewness and kurtosis"),
    "d.nonnormality.explain": (
        "تحكّم كامل في شكل التوزيع ليطابق الظواهر الواقعية — مثل التواء موجب "
        "قوي لمحاكاة بيانات الدخل، أو التواء سالب لبيانات الأداء — ممّا يسمح "
        "باختبار النموذج في ظل عدم تحقق الاعتدالية.",
        "Full control of distribution shape so it matches reality: strong "
        "positive skew for income, negative skew for performance ratings. This "
        "is how you test a model under non-normality."),
    "d.skewness": ("الالتواء", "Skewness"),
    "d.kurtosis": ("التفلطح", "Kurtosis"),
    "d.kurtosis.hint": ("تفلطح زائد: 0 = توزيع طبيعي",
                        "Excess kurtosis: 0 means normal"),
    "d.use_nonnormal": ("تشغيل محرك التوزيعات غير الطبيعية (Vale-Maurelli)",
                        "Enable the non-normal engine (Vale-Maurelli)"),
    "d.default_skew": ("الالتواء الافتراضي لكل الأسئلة",
                       "Default skewness for all items"),
    "d.default_kurt": ("التفلطح الافتراضي لكل الأسئلة",
                       "Default kurtosis for all items"),
    "d.infeasible": (
        "تركيبة الالتواء والتفلطح غير قابلة للتحقيق رياضيًا — يجب أن يكون "
        "التفلطح أكبر من (الالتواء² − 2).",
        "This skewness/kurtosis pair is mathematically impossible: kurtosis "
        "must exceed skewness² − 2."),

    "d.variation": ("التباين الواقعي بين الأسئلة والمتغيرات",
                    "Real-world variation"),
    "d.variation.explain": (
        "في البيانات الحقيقية لا تتساوى متوسطات الأسئلة ولا انحرافاتها ولا "
        "تشبعاتها، ولا تأتي المسارات أرقامًا مدوّرة. هذا الخيار يسحب مجتمعًا "
        "واقعيًا حول نموذجك: لكل متغير مستوى خاص، ولكل سؤال صعوبة وتشتت خاصان، "
        "وتتفاوت التشبعات والمسارات قليلًا حول القيم المخططة دون أن تتغير "
        "إشارتها أو دلالتها المطلوبة.",
        "In real data item means, spreads and loadings are never equal, and "
        "paths are never round numbers. This draws one realistic population "
        "around your model: each construct gets its own level, each item its "
        "own difficulty and spread, and loadings and paths scatter a little "
        "around the planned values without changing sign or the requested "
        "significance."),
    "d.styles": ("أسلوب الإجابة عند كل مستجيب", "How each respondent answers"),
    "d.styles.explain": (
        "المستجيبون لا يستخدمون المقياس بالطريقة نفسها: بعضهم يختار الطرفين "
        "(1 و5) كلما وافق أو رفض، وبعضهم يلزم المنتصف، وبعضهم يوافق على أي "
        "عبارة حتى العبارات المعكوسة. يأخذ كل مستجيب أسلوبًا خاصًا به في كل "
        "الأسئلة، فتظهر البيانات كما تُجمع فعلًا. يضيف ذلك قدرًا صغيرًا من "
        "تباين الطريقة المشترك (يحرّك المسار المعياري نحو 0.02 في المستوى "
        "الواقعي).",
        "Respondents do not use the scale alike: some pick the ends (1 and 5) "
        "whenever they agree or disagree, some keep to the middle, and some "
        "agree with any statement, reverse-worded ones included. Each "
        "respondent keeps one style across all the items, as in collected "
        "data. This adds a little shared method variance (a standardised path "
        "moves by about 0.02 at the realistic level)."),
    "d.styles.level": ("مقدار اختلاف الأسلوب", "Amount of style difference"),
    "d.styles.extreme": ("الأطراف مقابل المنتصف", "Extremes versus midpoint"),
    "d.styles.extreme.hint": (
        "مدى اختلاف المستجيبين بين من يختار الطرفين ومن يلزم المنتصف.",
        "How far respondents range from always picking the ends to keeping "
        "to the middle."),
    "d.styles.acquiescence": ("الميل للموافقة", "Agreeing regardless"),
    "d.styles.acquiescence.hint": (
        "مدى اختلاف المستجيبين في الموافقة على العبارات أيًّا كان مضمونها.",
        "How far respondents differ in agreeing with statements whatever "
        "they say."),
    "d.variation.level": ("مقدار التباين", "Amount of variation"),
    "d.variation.none": ("بدون (نموذج مثالي)", "None (textbook model)"),
    "d.variation.mild": ("خفيف", "Mild"),
    "d.variation.realistic": ("واقعي (موصى به)", "Realistic (recommended)"),
    "d.variation.strong": ("قوي", "Strong"),
    "d.variation.custom": ("مخصّص", "Custom"),
    "d.variation.construct_level": ("تفاوت مستوى المتغيرات",
                                    "Construct level spread"),
    "d.variation.construct_level.hint": (
        "بوحدات الانحراف المعياري للاستجابة الكامنة. القيمة 0.30 تباعد بين "
        "متوسطات المتغيرات بنحو ربع درجة على مقياس خماسي.",
        "In SD units of the latent response. 0.30 puts construct means about "
        "a quarter of a point apart on a five-point scale."),
    "d.variation.item_level": ("تفاوت صعوبة الأسئلة", "Item difficulty spread"),
    "d.variation.item_level.hint": (
        "مقدار اختلاف متوسط كل سؤال عن متوسط متغيره.",
        "How far each item's mean departs from its construct's."),
    "d.variation.item_spread": ("تفاوت تشتت الأسئلة", "Item spread variation"),
    "d.variation.item_spread.hint": (
        "يجعل الانحرافات المعيارية للأسئلة غير متساوية.",
        "Makes the items' standard deviations differ."),
    "d.variation.loading": ("تفاوت التشبعات", "Loading scatter"),
    "d.variation.loading.hint": (
        "الانحراف المعياري للتشبع في المجتمع حول القيمة المخططة.",
        "SD of each population loading around its planned value."),
    "d.variation.path": ("تفاوت المسارات", "Path scatter"),
    "d.variation.path.hint": (
        "الانحراف المعياري للمسار في المجتمع حول القيمة المخططة. لا يغيّر "
        "إشارة المسار ولا ينقصه عن ثلاثة أرباع قيمته، والمسارات المطلوب أن "
        "تكون غير دالة تبقى كما هي.",
        "SD of each population path around its planned value. It never "
        "changes a path's sign or shrinks it below three quarters of its "
        "value, and paths meant to be non-significant are left alone."),

    "d.variation.shares": ("تفاوت النسب الديموغرافية",
                           "Scatter of demographic shares"),
    "d.variation.shares.hint": (
        "النسب التي تكتبها للفئات تقديرات مدوّرة (60/40)، ونسب المجتمع الذي "
        "تأتي منه العينة لا تطابقها تمامًا. القيمة هي الانحراف المعياري "
        "لنسبة مخطط لها 50% بالنقاط المئوية. لا تُستخدم مع الحصص الدقيقة.",
        "The shares you enter are round guesses (60/40), and the population "
        "a sample comes from never matches them exactly. The value is the "
        "standard deviation of a planned 50% share, in percentage points. "
        "Not used with exact quotas."),
    "d.variation.tail": ("الإجابات عند أطراف المقياس", "Answers at the scale ends"),
    "d.variation.tail.hint": (
        "نسبة من إجابات كل سؤال تُوزَّع بالتساوي على كل الفئات، فيظهر بعض من "
        "يختارون «غير موافق بشدة» حتى في المقاييس التي يميل أغلبها للموافقة، "
        "كما في أي عينة حقيقية.",
        "A share of each item's answers spread evenly over all categories, so "
        "a few respondents pick 'strongly disagree' even on a scale most "
        "people agree with, as in any real sample."),

    "d.noise": ("حقن التشويش العشوائي", "Noise injection"),
    "d.noise.explain": (
        "إضافة تباين غير مفسَّر لتجنّب المطابقة المفرطة (Overfitting)، لتظهر "
        "البيانات وكأنها جُمعت من عينة بشرية حقيقية.",
        "Unexplained variance that keeps the data from fitting too perfectly, "
        "so it reads like a real human sample."),
    "d.noise.enable": ("تشغيل التشويش", "Enable noise"),
    "d.unique_inflation": ("تضخيم تباين الخطأ", "Unique-variance inflation"),
    "d.unique_inflation.hint": (
        "1.0 = بلا تغيير. القيم الأعلى تُضعف الثبات كما يحدث في القياس الواقعي.",
        "1.0 leaves it alone. Higher values weaken reliability the way real "
        "measurement does."),
    "d.careless": ("نسبة المستجيبين غير المبالين", "Careless respondents"),
    "d.careless.explain": (
        "مستجيبون يجيبون دون قراءة: الإجابة نفسها لكل الأسئلة، أو يقرؤون "
        "أول الاستبيان ثم يكررون الإجابة نفسها لما تبقّى، أو يختارون "
        "عشوائيًا. يعود كل استبيان إلكتروني بنسبة منهم (غالبًا بين 2% و10%)، "
        "ويحذفهم الباحث قبل التحليل. النسبة هنا من إجمالي الاستجابات في "
        "الملف. وعند إضافتهم فوق حجم العينة تتحقق كل النتائج المخططة على "
        "العينة بعد حذفهم، ويذكر البرنامج أرقام صفوفهم.",
        "Respondents who answer without reading: the same answer to every "
        "question, a careful start that turns into one repeated answer, or "
        "random clicks. Every online survey brings some back (often 2% to "
        "10%), and researchers remove them before analysing. The share is of "
        "all the responses in the file. Added on top of the sample, every "
        "planned result holds once they are removed, and the program says "
        "which rows they are."),
    "d.careless_style": ("نمط عدم المبالاة", "Careless style"),
    "d.careless.realistic": ("واقعي: مزيج من الأنواع الثلاثة",
                             "Realistic: a mix of all three"),
    "d.careless.random": ("عشوائي", "Random"),
    "d.careless.straightline": ("خط مستقيم", "Straight-lining"),
    "d.careless.mixed": ("مختلط", "Mixed"),
    "d.careless_screened": (
        "إضافتهم فوق حجم العينة (يحذفهم الباحث قبل التحليل)",
        "Add them on top of the sample (removed before analysis)"),
    "d.outliers": ("نسبة القيم الشاذة", "Outliers"),
    "d.outlier_magnitude": ("حجم الشذوذ (بالانحرافات المعيارية)",
                            "Outlier magnitude (SD)"),
    "d.missing": ("البيانات المفقودة", "Missing data"),
    "d.missing_mechanism": ("آلية الفقد", "Missingness mechanism"),
    "d.missing.none": ("لا يوجد فقد", "None"),
    "d.missing.mcar": ("فقد عشوائي تمامًا (MCAR)",
                       "Missing completely at random (MCAR)"),
    "d.missing.mar": ("فقد عشوائي مشروط (MAR)", "Missing at random (MAR)"),
    "d.missing_proportion": ("نسبة الفقد", "Missing proportion"),
    "d.mar_driver": ("المتغير المسبّب للفقد", "Driver of missingness"),
    "d.jitter": ("اهتزاز القياس", "Measurement jitter"),
    "d.seed": ("بذرة العشوائية", "Random seed"),
    "d.seed.hint": ("نفس البذرة تعطي نفس البيانات في كل مرة — لإمكانية التكرار",
                    "The same seed always reproduces the same dataset"),
    "d.engine": ("محرك التوليد", "Generation engine"),
    "d.engine.auto": ("تلقائي", "Automatic"),
    "d.engine.covariance": ("من مصفوفة التغاير", "From the covariance matrix"),
    "d.engine.scores": ("من درجات المتغيرات الكامنة", "From latent scores"),
    "d.engine.hint": (
        "التوليد من مصفوفة التغاير أدق في مطابقة التوزيعات؛ والتوليد من الدرجات "
        "ضروري عند وجود تفاعل بين متغيرين كامنين.",
        "Generating from the covariance matrix matches the distributions most "
        "precisely; latent scores are required when the model has an "
        "interaction term."),

    # ---- stage 4: power ----------------------------------------------- #
    "p.sample_size": ("حجم العينة", "Sample size"),
    "p.mode": ("طريقة التحديد", "How to decide"),
    "p.mode.suggest": ("اقترح الحجم الأمثل", "Suggest the optimal N"),
    "p.mode.fixed": ("حجم محدّد", "Fixed N"),
    "p.n": ("عدد الحالات (N)", "Number of cases (N)"),
    "p.target_power": ("القوة الإحصائية المستهدفة", "Target power"),
    "p.alpha": ("مستوى الدلالة α", "Significance level α"),
    "p.method": ("أسلوب التحليل", "Method"),
    "p.method.close_fit": ("اختبار التوفيق القريب (MacCallum وآخرون، 1996)",
                           "Test of close fit (MacCallum et al., 1996)"),
    "p.method.satorra": ("قوة كل مسار (Satorra-Saris)",
                         "Per-path power (Satorra-Saris)"),
    "p.method.monte_carlo": ("محاكاة مونت كارلو", "Monte Carlo"),
    "p.method.rule": ("القواعد الإرشادية", "Rules of thumb"),
    "p.rmsea_null": ("RMSEA الصفري", "Null RMSEA"),
    "p.rmsea_alt": ("RMSEA البديل", "Alternative RMSEA"),
    "p.mc_reps": ("عدد التكرارات", "Replications"),
    "p.df": ("درجات الحرية", "Degrees of freedom"),
    "p.free_params": ("عدد المعالم المقدَّرة", "Free parameters"),
    "p.moments": ("عدد العناصر في مصفوفة التغاير", "Observed moments"),
    "p.recommended": ("الحجم الموصى به", "Recommended N"),
    "p.achieved_power": ("القوة المتحققة", "Achieved power"),
    "p.curve": ("منحنى القوة", "Power curve"),
    "p.rule_per_param": ("حالات لكل معلمة", "Cases per parameter"),
    "p.rule_per_item": ("حالات لكل سؤال", "Cases per item"),
    "p.compute": ("احسب حجم العينة", "Compute sample size"),
    "p.explain": (
        "يستند الحساب إلى التعقيد الهيكلي للنموذج (درجات الحرية) لضمان قوة "
        "إحصائية كافية لاكتشاف التأثيرات المستهدفة، دون تضخيم العينة بغير داعٍ.",
        "The calculation uses the structural complexity of the model (its "
        "degrees of freedom) to reach adequate power for the effects you are "
        "targeting, without inflating N for no reason."),

    # ---- stage 5: targeting ------------------------------------------- #
    "t.fit_target": ("جودة التوفيق المستهدفة", "Target model fit"),
    "t.fit_target.explain": (
        "يستخدم البرنامج خوارزميات الهندسة العكسية لضبط مصفوفة التغاير بحيث "
        "تطابق النتائج مؤشرات التوفيق التي تختارها، مع الحفاظ على معالم النموذج "
        "كما حدّدتها بالضبط (طريقة Cudeck & Browne, 1992).",
        "The engine reverse-engineers the covariance matrix so the fitted "
        "indices land on the level you choose, while keeping your specified "
        "parameters as the exact minimiser (Cudeck & Browne, 1992)."),
    "t.enable_fit": ("تشغيل استهداف التوفيق", "Enable fit targeting"),
    "t.level": ("المستوى المستهدف", "Target level"),
    "t.method": ("أسلوب حقن الخطأ", "Model-error method"),
    "t.method.cudeck": ("Cudeck-Browne (يحافظ على المعالم)",
                        "Cudeck-Browne (parameter-preserving)"),
    "t.method.residual": ("اضطراب البواقي (أسرع)", "Residual perturbation (faster)"),
    "t.method.none": ("بلا حقن (توفيق مثالي)", "None (perfect fit)"),
    "t.tolerance": ("هامش التفاوت المقبول", "Tolerance"),
    "t.max_rounds": ("أقصى عدد لدورات المعايرة", "Maximum calibration rounds"),

    # -- quality targets (CB-SEM and PLS-SEM) ---------------------------- #
    "q.card": ("أهداف جودة القياس والنموذج (CB-SEM و PLS-SEM)",
               "Quality targets (CB-SEM and PLS-SEM)"),
    "q.explain": (
        "اختر مستوى الجودة الذي يجب أن تُظهره البيانات عند تحليلها. "
        "CB-SEM (AMOS و lavaan): التشبعات المعيارية، ألفا كرونباخ، الثبات "
        "المركّب، AVE، فورنيل-لاركر، HTMT، ومؤشرات المطابقة CMIN/DF و CFI و "
        "TLI و IFI و NFI و GFI و AGFI و RMSEA و SRMR. PLS-SEM (SmartPLS): "
        "التشبعات الخارجية، ألفا، rho_A، rho_C، AVE، فورنيل-لاركر، HTMT، VIF "
        "الخارجي والداخلي، SRMR، NFI، rms_theta و Q². يعدّل البرنامج تشبعات "
        "المجتمع ومستوى سوء المطابقة جولةً بعد جولة حتى تجتاز العينة الحدود، "
        "مع إبقاء التشبعات متفاوتة كما في البيانات المجمّعة فعلًا. ما تحدده "
        "المسارات المخططة وحدها (HTMT و VIF الداخلي و Q²) يُفحص ويُبلَّغ عنه "
        "دون فرضه.",
        "Choose the quality the data must show when analysed. CB-SEM (AMOS, "
        "lavaan): standardised loadings, Cronbach's alpha, composite "
        "reliability, AVE, Fornell-Larcker, HTMT and the fit indices CMIN/DF, "
        "CFI, TLI, IFI, NFI, GFI, AGFI, RMSEA and SRMR. PLS-SEM (SmartPLS): "
        "outer loadings, alpha, rho_A, rho_C, AVE, Fornell-Larcker, HTMT, "
        "outer and inner VIF, SRMR, NFI, rms_theta and Q². The program moves "
        "the population loadings and the injected misfit round by round until "
        "the sample passes, keeping the loadings uneven as collected data "
        "are. What the planned paths alone decide (HTMT, inner VIF, Q²) is "
        "checked and reported, not forced."),
    "q.cb": ("مستوى الجودة في CB-SEM (AMOS)", "CB-SEM quality (AMOS, lavaan)"),
    "q.pls": ("مستوى الجودة في PLS-SEM (SmartPLS)",
              "PLS-SEM quality (SmartPLS)"),
    "q.pls_significance": ("مسارات PLS تتبع نمط الدلالة المطلوب",
                           "PLS paths follow the requested significance pattern"),
    "q.max_rounds": ("أقصى عدد لجولات الجودة", "Maximum quality rounds"),
    "q.report_pls": ("تحليل البيانات بطريقة PLS-SEM أيضًا في النتائج",
                     "Also analyse the data with PLS-SEM in the results"),
    "q.pls_bootstrap": ("عدد عينات البوتستراب في PLS-SEM",
                        "PLS-SEM bootstrap samples"),
    "q.criteria": ("حدود المستويات المختارة", "Cut-offs of the chosen levels"),
    "q.h.criterion": ("المعيار", "Criterion"),
    "q.h.cb": ("CB-SEM", "CB-SEM"),
    "q.h.pls": ("PLS-SEM", "PLS-SEM"),
    "quality.off": ("متوقف", "Off"),
    "quality.acceptable": ("مقبول", "Acceptable"),
    "quality.good": ("جيد", "Good"),
    "quality.excellent": ("ممتاز", "Excellent"),
    "q.c.loading": ("التشبع", "Loading"),
    "q.c.second_order": ("تشبع الرتبة الثانية", "Second-order loading"),
    "q.c.outer_vif": ("VIF الخارجي", "Outer VIF"),
    "q.c.alpha": ("ألفا كرونباخ", "Cronbach's alpha"),
    "q.c.cr": ("الثبات المركّب CR", "Composite reliability (CR)"),
    "q.c.rho_a": ("rho_A", "rho_A"),
    "q.c.rho_c": ("rho_C (الثبات المركّب)", "rho_C (composite reliability)"),
    "q.c.ave": ("متوسط التباين المستخلص AVE", "AVE"),
    "q.c.reliability_max": ("الحد الأعلى للثبات (تكرار البنود)",
                            "Reliability ceiling (redundant items)"),
    "q.c.alpha_max": ("ألفا ≤ الحد الأعلى", "Alpha ≤ ceiling"),
    "q.c.cr_max": ("CR ≤ الحد الأعلى", "CR ≤ ceiling"),
    "q.c.rho_a_max": ("rho_A ≤ الحد الأعلى", "rho_A ≤ ceiling"),
    "q.c.rho_c_max": ("rho_C ≤ الحد الأعلى", "rho_C ≤ ceiling"),
    "q.c.fornell_larcker": ("فورنيل-لاركر", "Fornell-Larcker"),
    "q.c.htmt": ("HTMT", "HTMT"),
    "q.c.inner_vif": ("VIF الداخلي", "Inner VIF"),
    "q.c.q2": ("Q² (بلايندفولدينج)", "Q² (blindfolding)"),
    "q.c.significance": ("دلالة المسار في PLS", "PLS path significance"),
    "q.c.cmin_df": ("CMIN/DF", "CMIN/DF"),
    "q.c.cfi": ("CFI", "CFI"),
    "q.c.tli": ("TLI", "TLI"),
    "q.c.ifi": ("IFI", "IFI"),
    "q.c.nfi": ("NFI", "NFI"),
    "q.c.gfi": ("GFI", "GFI"),
    "q.c.agfi": ("AGFI", "AGFI"),
    "q.c.rmsea": ("RMSEA", "RMSEA"),
    "q.c.srmr": ("SRMR", "SRMR"),
    "q.c.srmr_saturated": ("SRMR (النموذج المشبع)", "SRMR (saturated model)"),
    "q.c.rms_theta": ("rms_theta", "rms_theta"),
    "q.f.indicator": ("المؤشرات", "Indicators"),
    "q.f.reliability": ("الثبات والصدق التقاربي", "Reliability and convergence"),
    "q.f.validity": ("الصدق التمايزي", "Discriminant validity"),
    "q.f.structural": ("النموذج البنائي", "Structural model"),
    "q.f.fit": ("المطابقة", "Model fit"),
    "q.yes": ("نعم", "Yes"),
    "q.no": ("لا (بنيوي)", "No (structural)"),
    "q.change.item_loading": ("تشبع بند", "Item loading"),
    "q.change.second_order_loading": ("تشبع بُعد على الرتبة الثانية",
                                      "Second-order loading"),
    "q.change.rmsea": ("RMSEA المستهدف", "Target RMSEA"),
    "q.tab": ("الجودة المستهدفة", "Quality targets"),
    "q.none": ("لم تُحدَّد أهداف جودة. اخترها من صفحة الاستهداف.",
               "No quality target was set. Choose one on the targeting page."),
    "q.summary": ("ملخص الجودة", "Quality summary"),
    "q.failures": ("الفحوص التي لم تجتز الحد", "Checks that failed"),
    "q.checks": ("كل فحوص الجودة", "Every quality check"),
    "q.adjustments": ("ما عدّله البرنامج في المجتمع", "What the program adjusted"),
    "q.all_pass": ("اجتازت البيانات كل فحوص الجودة المطلوبة.",
                   "The data pass every quality check asked for."),
    "pls.tab": ("PLS-SEM", "PLS-SEM"),
    "pls.none": ("لم يُجرَ تحليل PLS-SEM. فعّله من صفحة الاستهداف.",
                 "PLS-SEM was not run. Turn it on on the targeting page."),
    "pls.iterations": ("عدد التكرارات", "Iterations"),
    "pls.bootstrap": ("عينات البوتستراب", "Bootstrap samples"),
    "pls.two_stage": ("نهج المرحلتين (رتبة ثانية / تفاعل)",
                      "Two-stage approach (higher-order / interaction)"),
    "pls.method_note": (
        "خوارزمية PLS (لوهمولر) بالوضع A ومخطط المسارات، على البيانات بعد "
        "إعادة ترميز البنود المعكوسة واستبدال القيم المفقودة بالمتوسط، كما "
        "يفعل SmartPLS. الرتبة الثانية بالنهج المضمّن على مرحلتين.",
        "Lohmöller's PLS algorithm, Mode A, path weighting scheme, on the data "
        "after reverse items are recoded and missing values replaced by the "
        "mean, as SmartPLS does. Higher-order constructs use the embedded "
        "two-stage approach."),
    "pls.reliability": ("الثبات والصدق التقاربي (ألفا، rho_A، rho_C، AVE)",
                        "Reliability and convergent validity (alpha, rho_A, rho_C, AVE)"),
    "pls.outer": ("التشبعات والأوزان الخارجية و VIF", "Outer loadings, weights and VIF"),
    "pls.fornell": ("معيار فورنيل-لاركر (PLS)", "Fornell-Larcker criterion (PLS)"),
    "pls.htmt": ("مصفوفة HTMT", "HTMT matrix"),
    "pls.htmt_ci": ("HTMT مع الحد العلوي لفترة الثقة (بوتستراب)",
                    "HTMT with its bootstrap upper bound"),
    "pls.htmt2": ("مصفوفة HTMT2", "HTMT2 matrix"),
    "pls.cross": ("التشبعات المتقاطعة", "Cross-loadings"),
    "pls.inner_vif": ("VIF الداخلي (التداخل الخطي البنائي)",
                      "Inner VIF (structural collinearity)"),
    "pls.paths": ("معاملات المسارات (بوتستراب) و f²", "Path coefficients (bootstrap) and f²"),
    "pls.r2": ("R² و R² المعدّل و Q²", "R², adjusted R² and Q²"),
    "pls.indirect": ("الآثار غير المباشرة المحددة (الوساطة)",
                     "Specific indirect effects (mediation)"),
    "pls.total": ("الآثار الكلية", "Total effects"),
    "pls.fit": ("مطابقة النموذج: SRMR و d_ULS و d_G و NFI و rms_theta",
                "Model fit: SRMR, d_ULS, d_G, NFI and rms_theta"),
    "pls.predict": ("PLSpredict على مستوى المؤشرات", "PLSpredict, indicators"),
    "pls.predict_lv": ("PLSpredict على مستوى المتغيرات", "PLSpredict, constructs"),
    "pls.collinearity": ("VIF التداخل الكامل (تحيز الطريقة المشتركة)",
                         "Full collinearity VIF (common method bias)"),
    "status.pls": ("جارٍ تحليل PLS-SEM…", "Running PLS-SEM…"),
    "h.indicator": ("المؤشر", "Indicator"),
    "h.weight": ("الوزن", "Weight"),
    "h.weight_p": ("p للوزن", "Weight p"),
    "h.indicator_reliability": ("ثبات المؤشر", "Indicator reliability"),
    "h.vif": ("VIF", "VIF"),
    "h.ci_lo": ("الحد الأدنى 2.5%", "2.5% CI"),
    "h.ci_hi": ("الحد الأعلى 97.5%", "97.5% CI"),
    "h.t": ("قيمة t", "t"),
    "h.rho_a": ("rho_A", "rho_A"),
    "h.rho_c": ("rho_C", "rho_C"),
    "h.level": ("المستوى", "Level"),
    "h.beta": ("المعامل β", "β"),
    "h.f2": ("f²", "f²"),
    "h.f2_size": ("حجم f²", "f² size"),
    "h.r2": ("R²", "R²"),
    "h.r2_adj": ("R² المعدّل", "Adjusted R²"),
    "h.r2_p": ("p لـ R²", "R² p"),
    "h.r2_level": ("قوة R²", "R² level"),
    "h.q2": ("Q²", "Q²"),
    "h.q2_size": ("حجم Q²", "Q² size"),
    "h.q2_predict": ("Q²predict", "Q²predict"),
    "h.construct_a": ("المتغير الأول", "Construct A"),
    "h.construct_b": ("المتغير الثاني", "Construct B"),
    "h.htmt2": ("HTMT2", "HTMT2"),
    "h.saturated": ("النموذج المشبع", "Saturated model"),
    "h.estimated": ("النموذج المقدَّر", "Estimated model"),
    "h.hi95": ("HI95", "HI95"),
    "h.hi99": ("HI99", "HI99"),
    "h.direct": ("الأثر المباشر", "Direct effect"),
    "h.direct_p": ("p المباشر", "Direct p"),
    "h.total_indirect": ("الأثر غير المباشر الكلي", "Total indirect effect"),
    "h.total_indirect_p": ("p غير المباشر الكلي", "Total indirect p"),
    "h.total": ("الأثر الكلي", "Total effect"),
    "h.vaf": ("VAF", "VAF"),
    "h.mediation": ("نوع الوساطة", "Mediation type"),
    "h.chain": ("المسار", "Chain"),
    "h.indirect": ("الأثر غير المباشر", "Indirect effect"),
    "h.pls_rmse": ("RMSE (PLS)", "PLS RMSE"),
    "h.lm_rmse": ("RMSE (LM)", "LM RMSE"),
    "h.pls_mae": ("MAE (PLS)", "PLS MAE"),
    "h.lm_mae": ("MAE (LM)", "LM MAE"),
    "h.rmse": ("RMSE", "RMSE"),
    "h.mae": ("MAE", "MAE"),
    "h.approach": ("الطريقة", "Approach"),
    "h.family": ("المجموعة", "Group"),
    "h.subject": ("موضوع الفحص", "Subject"),
    "h.owner": ("المتغير / المقارن", "Construct / partner"),
    "h.rule": ("الحد", "Cut-off"),
    "h.adjusted": ("يعدّله البرنامج", "Adjusted by the program"),
    "h.checks": ("عدد الفحوص", "Checks"),
    "h.failed": ("لم يجتز", "Failed"),
    "h.before": ("قبل", "Before"),
    "h.after": ("بعد", "After"),
    "h.reason": ("السبب", "Reason"),
    "h.change": ("التعديل", "Change"),
    "h.quality_failures": ("فحوص جودة لم تجتز", "Quality checks failing"),
    "h.loadings_moved": ("تشبعات عُدّلت", "Loadings moved"),

    "fit.perfect": ("مثالي", "Perfect"),
    "fit.excellent": ("ممتاز", "Excellent"),
    "fit.good": ("جيد جدًا", "Good"),
    "fit.acceptable": ("مقبول", "Acceptable"),
    "fit.marginal": ("حدّي", "Marginal"),
    "fit.poor": ("ضعيف", "Poor"),
    "fit.custom": ("مخصّص", "Custom"),

    "t.significance": ("توجيه الدلالة الإحصائية", "Significance targeting"),
    "t.significance.explain": (
        "خصّص كل مسار ليكون دالًا إحصائيًا (p < 0.05) بقوة تأثير محددة، أو غير "
        "دال، بحسب السيناريو الذي ترغب في اختباره.",
        "Aim each path at statistical significance (p < 0.05) with a chosen "
        "effect size, or at non-significance, depending on the scenario you "
        "want to test."),
    "t.enable_significance": ("تشغيل توجيه الدلالة", "Enable significance targeting"),
    "t.null_coefficient": ("معامل المسارات غير الدالة",
                           "Coefficient for non-significant paths"),
    "t.max_resamples": ("أقصى عدد لإعادة السحب", "Maximum resamples"),
    "t.enforce_null": ("إلزام المسارات غير المستهدفة بعدم الدلالة",
                       "Require untargeted paths to stay non-significant"),
    "t.per_path": ("حالة كل مسار", "Per-path status"),
    "t.achieved": ("المتحقق", "Achieved"),
    "t.requested": ("المطلوب", "Requested"),
    "t.calibration": ("سجل المعايرة", "Calibration log"),
    "t.round": ("الدورة", "Round"),
    "t.injected": ("الخطأ المحقون (RMSEA)", "Injected RMSEA"),
    "t.realised_rmsea": ("RMSEA المتحقق", "Realised RMSEA"),
    "t.target_rmsea": ("RMSEA المستهدف", "Target RMSEA"),
    "t.deviation": ("الانحراف عن الهدف", "Deviation from target"),
    "t.draws": ("عدد السحبات", "Draws"),
    "t.significance_ok": ("نمط الدلالة مطابق", "Significance pattern matched"),
    "t.specified": ("القيمة المحددة", "Specified"),

    # ---- stage 6: results --------------------------------------------- #
    "r.results": ("النتائج", "Results"),
    "r.data_preview": ("معاينة البيانات", "Data preview"),
    "r.descriptives": ("الإحصاءات الوصفية", "Descriptive statistics"),
    "r.reliability": ("مؤشرات الثبات", "Reliability"),
    "r.reliability.explain": (
        "ألفا كرونباخ والثبات المركب (CR) يقيسان اتساق الأسئلة داخل كل متغير "
        "كامن؛ والمعيار المتعارف عليه هو ≥ 0.70. ومتوسط التباين المستخلص (AVE) "
        "يقيس الصدق التقاربي، ومعياره ≥ 0.50.",
        "Cronbach's alpha and composite reliability measure how consistently "
        "a construct's items hang together; the convention is >= 0.70. The "
        "average variance extracted measures convergent validity, and its "
        "convention is >= 0.50."),
    "r.validity": ("مؤشرات الصدق", "Validity"),
    "r.fit": ("مؤشرات جودة المطابقة", "Model fit indices"),
    "r.estimates": ("تقديرات المعالم", "Parameter estimates"),
    "r.loadings": ("التشبعات", "Loadings"),
    "r.paths": ("معاملات المسار", "Path coefficients"),
    "r.indirect": ("التأثيرات غير المباشرة", "Indirect effects"),
    "r.r_squared": ("معامل التحديد R²", "R-squared"),

    "r.alpha": ("ألفا كرونباخ", "Cronbach's alpha"),
    "r.cr": ("الثبات المركب", "Composite reliability"),
    "r.omega": ("أوميغا", "Omega"),
    "r.ave": ("متوسط التباين المستخلص", "Average variance extracted"),
    "r.sqrt_ave": ("الجذر التربيعي لـ AVE", "√AVE"),
    "r.convergent": ("الصدق التقاربي", "Convergent validity"),
    "r.discriminant": ("الصدق التمايزي", "Discriminant validity"),
    "r.fornell": ("معيار فورنيل-لاركر", "Fornell-Larcker criterion"),
    "r.htmt": ("نسبة التباين المشترك غير المتجانس HTMT",
               "Heterotrait-monotrait ratio (HTMT)"),
    "r.item_total": ("ارتباط السؤال بالدرجة الكلية", "Item-total correlation"),
    "r.alpha_dropped": ("ألفا عند حذف السؤال", "Alpha if item dropped"),
    "r.inter_item": ("متوسط الارتباط البيني", "Mean inter-item correlation"),

    "r.chi2": ("مربع كاي", "Chi-square"),
    "r.chi2_df": ("مربع كاي / درجات الحرية", "χ²/df"),
    "r.rmsea": ("جذر متوسط مربع خطأ التقريب RMSEA",
                "Root mean square error of approximation (RMSEA)"),
    "r.rmsea_ci": ("فترة ثقة RMSEA (90%)", "RMSEA 90% CI"),
    "r.pclose": ("احتمال التوفيق القريب", "p of close fit"),
    "r.cfi": ("مؤشر المطابقة المقارن CFI", "Comparative fit index (CFI)"),
    "r.tli": ("مؤشر توكر-لويس TLI", "Tucker-Lewis index (TLI)"),
    "r.nfi": ("مؤشر المطابقة المعياري NFI", "Normed fit index (NFI)"),
    "r.ifi": ("مؤشر المطابقة التزايدي IFI", "Incremental fit index (IFI)"),
    "r.srmr": ("جذر متوسط مربع البواقي المعياري SRMR",
               "Standardised root mean square residual (SRMR)"),
    "r.gfi": ("مؤشر جودة المطابقة GFI", "Goodness-of-fit index (GFI)"),
    "r.agfi": ("GFI المعدّل", "Adjusted GFI (AGFI)"),
    "r.aic": ("معيار أكايكي AIC", "Akaike information criterion (AIC)"),
    "r.bic": ("معيار بايز BIC", "Bayesian information criterion (BIC)"),

    "r.index": ("المؤشر", "Index"),
    "r.value": ("القيمة", "Value"),
    "r.threshold": ("المعيار", "Threshold"),
    "r.verdict": ("الحكم", "Verdict"),
    "r.interpretation": ("التفسير", "Interpretation"),
    "r.estimate": ("التقدير", "Estimate"),
    "r.se": ("الخطأ المعياري", "SE"),
    "r.z": ("القيمة الحرجة z", "z"),
    "r.p": ("مستوى الدلالة p", "p"),
    "r.std": ("المعياري", "Std."),
    "r.ci_lower": ("الحد الأدنى", "Lower"),
    "r.ci_upper": ("الحد الأعلى", "Upper"),
    "r.n": ("حجم العينة", "N"),
    "r.mean": ("المتوسط", "Mean"),
    "r.sd": ("الانحراف", "SD"),
    "r.median": ("الوسيط", "Median"),
    "r.min": ("الأدنى", "Min"),
    "r.max": ("الأعلى", "Max"),
    "r.missing": ("المفقود", "Missing"),
    "r.careless_note": (
        "يضم الملف {total} استجابة، منها {k} لمستجيبين غير مبالين في "
        "الصفوف: {rows}. كل النتائج في هذه الصفحة محسوبة على الاستجابات الـ "
        "{n} الأخرى، فاحذف هذه الصفوف قبل تحليل الملف.",
        "The file holds {total} responses, {k} of them from careless "
        "respondents, in rows {rows}. Every result on this page uses the "
        "other {n}, so remove those rows before analysing the file."),
    "r.floor": ("نسبة أدنى فئة", "Floor %"),
    "r.ceiling": ("نسبة أعلى فئة", "Ceiling %"),
    "r.mardia": ("اختبار مارديا للاعتدالية المتعددة",
                 "Mardia's multivariate normality test"),
    "r.shapiro": ("اختبار شابيرو-ويلك", "Shapiro-Wilk test"),

    "verdict.pass": ("مستوفى", "Pass"),
    "verdict.fail": ("غير مستوفى", "Fail"),
    "verdict.borderline": ("حدّي", "Borderline"),
    "verdict.significant": ("دال", "Significant"),
    "verdict.not_significant": ("غير دال", "Not significant"),

    # ---- actions / status --------------------------------------------- #
    "act.ok": ("موافق", "OK"),
    "act.cancel": ("إلغاء", "Cancel"),
    "act.close": ("إغلاق", "Close"),
    "act.apply": ("تطبيق", "Apply"),
    "act.reset": ("استرجاع", "Reset"),
    "act.back": ("السابق", "Back"),
    "act.next": ("التالي", "Next"),
    "act.run": ("تشغيل المحاكاة", "Run simulation"),
    "act.rerun": ("إعادة التشغيل", "Run again"),
    "act.export": ("تصدير", "Export"),
    "act.copy": ("نسخ", "Copy"),
    "act.save_report": ("حفظ التقرير", "Save report"),
    "act.browse": ("استعراض…", "Browse…"),
    "act.yes": ("نعم", "Yes"),
    "act.no": ("لا", "No"),

    "status.ready": ("جاهز", "Ready"),
    "status.validating": ("جارٍ فحص النموذج…", "Validating…"),
    "status.compiling": ("جارٍ بناء مصفوفات النموذج…", "Building model matrices…"),
    "status.generating": ("جارٍ توليد البيانات…", "Generating data…"),
    "status.estimating": ("جارٍ تقدير النموذج…", "Estimating the model…"),
    "status.calibrating": ("جارٍ معايرة مؤشرات التوفيق…", "Calibrating fit…"),
    "status.reporting": ("جارٍ إعداد التقرير…", "Building the report…"),
    "status.done": ("تمّت المحاكاة بنجاح", "Simulation complete"),
    "status.estimated": ("تم تقدير النموذج على البيانات الحالية",
                         "Model estimated on the current data"),
    "run.estimate.no_data": (
        "لا توجد بيانات لتقديرها بعد. ولّد البيانات أولًا من «تشغيل ← توليد البيانات».",
        "There is no data to estimate yet. Generate it first with Run > Generate data."),
    "run.estimate.stale": (
        "البيانات الحالية لا تحتوي على أعمدة للأسئلة: {names}. ولّد بيانات جديدة أولًا.",
        "The current data has no columns for: {names}. Generate new data first."),
    "status.cancelled": ("أُلغيت العملية", "Cancelled"),
    "status.elapsed": ("المنقضي {t}", "Elapsed {t}"),
    "status.eta": ("المتبقي تقريبًا {t}", "About {t} left"),
    "status.eta_pending": ("جارٍ تقدير الوقت المتبقي…", "Estimating time left…"),
    "status.eta_soon": ("يوشك على الانتهاء…", "Almost done…"),
    "status.failed": ("فشلت العملية", "Failed"),
    "status.power": ("جارٍ حساب القوة الإحصائية…", "Computing statistical power…"),
    "status.saved": ("تم حفظ المشروع: {name}", "Project saved: {name}"),
    "status.loaded": ("تم تحميل النموذج", "Model loaded"),
    "status.cleared": ("تم تفريغ النموذج", "Model cleared"),
    "err.unexpected": ("حدث خطأ غير متوقع ولم يكتمل الإجراء.",
                       "Something went wrong and the action did not finish."),

    # ---- validation panel --------------------------------------------- #
    "v.title": ("فحص النموذج", "Model check"),
    "v.no_issues": ("لا توجد ملاحظات — النموذج جاهز للمحاكاة",
                    "No issues. The model is ready to simulate."),
    "v.errors": ("أخطاء", "Errors"),
    "v.warnings": ("تحذيرات", "Warnings"),
    "v.info": ("ملاحظات", "Notes"),
    "v.hint": ("الإجراء المقترح", "Suggested fix"),
    "v.where": ("الموضع", "Location"),
    "v.blocked": ("لا يمكن التشغيل قبل معالجة الأخطاء",
                  "Fix the errors before running"),
    "v.rechecked": ("تمت إعادة الفحص", "Checked again"),
    "r.no_results": ("لا توجد نتائج بعد. اضغط «تشغيل المحاكاة» بالأسفل لتظهر هنا.",
                     "No results yet. Press “Run simulation” below to see them here."),
    "v.missing_ref": ("⚠ مرجع محذوف", "⚠ deleted reference"),

    # ---- dialogs ------------------------------------------------------ #
    "dlg.unsaved.title": ("تغييرات غير محفوظة", "Unsaved changes"),
    "dlg.unsaved.body": ("هل تريد حفظ التغييرات قبل المتابعة؟",
                         "Save your changes before continuing?"),
    "dlg.confirm_clear": ("سيُحذف النموذج الحالي بالكامل. هل تريد المتابعة؟",
                          "This clears the whole model. Continue?"),
    "dlg.export.title": ("تصدير البيانات والتقارير", "Export data and reports"),
    "dlg.export.formats": ("الصيغ", "Formats"),
    "dlg.export.include_latent": ("تضمين درجات المتغيرات الكامنة",
                                  "Include latent scores"),
    "dlg.export.include_shadow": ("تضمين القيم المتصلة قبل التفئية",
                                  "Include pre-categorisation values"),
    "dlg.export.lavaan": ("توليد صيغة lavaan لبرنامج R", "Emit lavaan syntax for R"),
    "dlg.export.mplus": ("توليد صيغة Mplus", "Emit Mplus syntax"),
    "dlg.export.directory": ("مجلد الحفظ", "Destination folder"),
    "dlg.export.done": ("تم التصدير إلى", "Exported to"),
    "dlg.about.body": (
        "بيئة محاكاة إحصائية متكاملة لتوليد بيانات تطابق الواقع الطبيعي، "
        "موجّهة لأبحاث العلوم الإنسانية والاجتماعية والسلوكية.",
        "An integrated statistical simulation environment for data that "
        "matches natural reality, aimed at research in the human, social and "
        "behavioural sciences."),

    # ---- example models ----------------------------------------------- #
    "ex.minimal": ("نموذج قياس أدنى (عاملان)", "Minimal two-factor CFA"),
    "ex.mediation": ("نموذج وساطة بسيط", "Simple mediation model"),
    "ex.second_order": ("نموذج هرمي من الدرجة الثانية", "Second-order model"),
    "ex.moderation": ("نموذج تعديل (تفاعل)", "Moderation model"),
    "ex.full": ("نموذج كامل معقّد", "Full complex model"),

    # ---- stage 2: complex realities (appended) ------------------------ #
    "x.auto_enable": ("تشغيل التوليد التلقائي للتحميلات المتقاطعة",
                      "Enable automatic cross-loading generation"),
    "x.magnitude_range.hint": (
        "يُسحب الحجم المطلق لكل تحميل متقاطع عشوائيًا من هذا المدى؛ "
        "والحد الأدنى لا يتجاوز الحد الأعلى أبدًا.",
        "The absolute magnitude of each generated cross-loading is drawn at "
        "random from this range; the low bound can never exceed the high one."),
    "x.self_loading": (
        "لا معنى لتحميل السؤال على عامله الأصلي (Home Factor)؛ اختر عاملًا آخر.",
        "A cross-loading onto the item's own home factor is meaningless; "
        "choose a different factor."),
    "x.same_item": (
        "لا يصح ربط خطأ السؤال بخطأ نفسه؛ اختر سؤالًا مختلفًا.",
        "An item cannot have a correlated error with itself; choose a "
        "different item."),
    "x.reason.hint": (
        "مبرّر نظري موجز يُذكر في التقرير، مثل تشابه صياغة السؤالين "
        "أو ورودهما في قسم واحد من الاستبانة.",
        "A short theoretical justification for the write-up: the two items are "
        "worded alike, or sit in the same block of the questionnaire."),
    "x.cross_loadings.empty": (
        "لا توجد تحميلات متقاطعة؛ نموذج القياس نظيف تمامًا",
        "No cross-loadings: the measurement model is perfectly clean"),
    "x.error_cov.empty": ("لا يوجد تغاير بين أخطاء القياس بعد",
                         "No correlated measurement errors yet"),
    "x.needs_items": (
        "أضف المتغيرات الكامنة وأسئلتها في المرحلة الأولى قبل إضافة التعقيدات",
        "Add constructs and their items in stage 1 before adding "
        "complications here"),
    "x.all_added": ("كل التركيبات الممكنة مضافة بالفعل",
                    "Every possible combination is already added"),
    "x.cmb_enable": ("تشغيل عامل طريقة القياس المشترك",
                     "Enable the common method factor"),
    "x.cmb_scope": ("نطاق عامل الطريقة", "Scope of the method factor"),
    "x.cmb_subset": ("أسئلة محددة فقط", "Selected items only"),
    "x.method_loadings": ("تشبعات عامل الطريقة", "Method-factor loadings"),
    "x.summary": ("حصيلة التعقيدات المضافة", "Complexity added to the model"),
    "x.df_cost": (
        "كل تعقيد تضيفه يُقدر كمعلمة إضافية، فيستهلك درجة حرية "
        "(Degree of Freedom) من ميزانية النموذج؛ ودرجات الحرية السالبة "
        "تعني نموذجًا غير مُعيَن.",
        "Every complication you add is one more estimated parameter, so it "
        "spends a degree of freedom from the model's budget; negative degrees "
        "of freedom mean an unidentified model."),

    # ---- stage 3 additions: distribution & generation engine ---------- #
    "d.clamp_feasible": (
        "تقييد الالتواء والتفلطح داخل المنطقة القابلة للتحقيق (Feasible Region)",
        "Clamp skewness and kurtosis to the feasible region"),
    "d.threshold_preview": ("معاينة العتبات ونسب الفئات",
                            "Threshold and category preview"),
    "d.apply_all_items": ("تطبيق على كل أسئلة النموذج", "Apply to every item"),
    "d.applied": ("تم تطبيق المقياس على {n} سؤال", "Scale applied to {n} items"),
    "d.apply_to_construct": ("تطبيق على المتغير الكامن المحدَّد",
                             "Apply to the selected latent variable"),
    "d.thresholds.unavailable": (
        "محرّك العتبات (Thresholds Engine) غير متاح في هذه النسخة، لذا تُعرض "
        "نسب متساوية للفئات كتقدير مؤقت فقط.",
        "The thresholds engine is unavailable in this build, so equal category "
        "proportions are shown as a placeholder only."),
    "d.custom_style.hint": (
        "النمط المخصّص لا يحمل شكلًا بذاته؛ تُحدَّد نسب الفئات أو نقاط القطع "
        "لكل سؤال على حدة، وتُعرض هنا نسب متساوية.",
        "The custom style carries no shape of its own: set the proportions or "
        "thresholds item by item. Equal proportions are shown here."),
    "d.reproducibility": ("إمكانية التكرار", "Reproducibility"),
    "d.new_seed": ("بذرة جديدة", "New seed"),
    "d.engine.resolved": ("المحرّك الذي سيعمل فعليًا", "Engine that will run"),
    "d.engine.forced_scores": (
        "وجود تفاعل بين متغيّرين كامنين (Latent Interaction) يفرض التوليد من "
        "درجات المتغيرات الكامنة، لأن حاصل ضرب متغيّرين كامنين لا يمكن تمثيله "
        "في مصفوفة التغاير.",
        "A latent interaction forces generation from latent scores: the product "
        "of two latent variables cannot be represented in a covariance matrix."),
    "d.engine.auto_resolved": (
        "الاختيار التلقائي استقرّ على التوليد من مصفوفة التغاير، لأن النموذج "
        "لا يتضمّن تفاعلًا بين متغيّرين كامنين.",
        "The automatic choice settles on the covariance matrix, because the "
        "model has no latent interaction."),

    # ---- stage 5 additions: fit and significance targeting ------------ #
    "t.saturated": (
        "النموذج مشبع (Saturated Model): درجات الحرية صفر أو أقل، فلا توجد "
        "جودة توفيق يمكن استهدافها؛ أضف أسئلة أو قيّد بعض المعالم أولًا.",
        "The model is saturated: with zero or negative degrees of freedom "
        "there is no fit to target. Add items, or constrain parameters, "
        "first."),
    "t.level.implies": (
        "يستهدف هذا المستوى قيمة RMSEA = {rmsea} مع حد أدنى متوقع "
        "لمؤشر CFI = {cfi}.",
        "This level targets RMSEA = {rmsea} with an expected CFI floor "
        "of {cfi}."),
    "t.target_rmsea": ("قيمة RMSEA المستهدفة", "Target RMSEA"),
    "t.use_cfi": ("استهداف مؤشر CFI كذلك (هدف ثانوي)",
                  "Also target CFI (secondary goal)"),
    "t.target_cfi": ("قيمة CFI المستهدفة", "Target CFI"),
    "t.use_srmr": ("استهداف مؤشر SRMR كذلك (هدف ثانوي)",
                   "Also target SRMR (secondary goal)"),
    "t.target_srmr": ("قيمة SRMR المستهدفة", "Target SRMR"),
    "t.thresholds": ("المعايير المتعارف عليها لمؤشرات التوفيق",
                     "Conventional fit thresholds"),
    "t.no_paths": (
        "لا توجد مسارات أو تفاعلات بعد؛ أضفها في مرحلة بناء النموذج ثم عُد "
        "إلى هنا لتوجيه دلالتها.",
        "No paths or interactions yet: add them in the model-specification "
        "stage, then come back here to aim them."),
    "t.targets_summary": (
        "مستهدف أن يكون دالًا: {sig} — مستهدف أن يكون غير دال: {null} — "
        "من إجمالي {total} علاقة في النموذج.",
        "Targeted significant: {sig} — targeted non-significant: {null} — "
        "out of {total} relationships in the model."),
    "t.realised_rmsea": ("قيمة RMSEA المتحققة", "Realised RMSEA"),
    "t.rounds_used": ("دورات المعايرة المنفَّذة", "Calibration rounds used"),
    "t.within_tolerance": ("داخل هامش التفاوت المقبول", "Within tolerance"),
    "t.outside_tolerance": ("خارج هامش التفاوت المقبول", "Outside tolerance"),
    "t.paths_matched": ("تحقّقت كل المسارات المستهدفة",
                       "Every targeted path matched"),
    "t.paths_unmatched": ("لم تتحقّق كل المسارات المستهدفة",
                          "Not every targeted path matched"),
    "t.no_calibration": (
        "لم تُجرَ معايرة بعد؛ شغّل المحاكاة الكاملة ليظهر سجل المعايرة "
        "ونتائجها هنا.",
        "No calibration run yet: run the full simulation and the calibration "
        "log will appear here."),

    # ---- stage 4 additions: power analysis & sample size -------------- #
    "p.complexity": ("تعقيد النموذج", "Model complexity"),
    "p.settings": ("إعدادات تحليل القوة الإحصائية",
                   "Power analysis settings"),
    "p.results": ("نتائج تحليل القوة الإحصائية", "Power analysis results"),
    "p.df.negative": (
        "درجات حرية النموذج صفر أو سالبة، أي أن النموذج مشبَع (Saturated) أو "
        "غير مُعيَّن (Under-identified)، فلا توجد له مطابقة كلية يمكن اختبار "
        "قوتها. قلّل عدد المعالم المقدَّرة أو أضف أسئلة قبل حساب حجم العينة.",
        "The model has zero or negative degrees of freedom, so it is saturated "
        "or under-identified and has no global fit to have power against. "
        "Estimate fewer parameters, or add items, before sizing the sample."),
    "p.n.hint": (
        "يُستخدم هذا العدد كما هو عند اختيار «حجم محدّد»، أما عند اختيار "
        "«اقترح الحجم الأمثل» فيحسبه البرنامج بنفسه.",
        "This number is used as it stands under “Fixed N”; under “Suggest the "
        "optimal N” the engine works it out for you."),
    "p.rmsea.hint": (
        "يقارن اختبار التوفيق القريب بين فرض صفري عند RMSEA الصفري وفرض بديل "
        "عند RMSEA البديل، وكلما تقاربت القيمتان احتاج الاختبار عينة أكبر "
        "للتمييز بينهما.",
        "The test of close fit pits a null RMSEA against an alternative RMSEA; "
        "the closer the two values, the larger the sample the test needs to "
        "tell them apart."),
    "p.mc_reps.hint": (
        "كل تكرار يولّد عينة كاملة ويقدّر النموذج عليها، فالعدد الكبير يرفع "
        "دقة القوة المقدَّرة ويطيل زمن الحساب.",
        "Each replication generates a full sample and fits the model to it, so "
        "a high count buys precision at the cost of time."),
    "p.criterion": ("المحك", "Criterion"),
    "p.rules_of_thumb": ("القواعد الإرشادية لحجم العينة",
                         "Sample-size rules of thumb"),
    "p.kline_min": ("الحد الأدنى عند كلاين (200 حالة)",
                    "Kline's minimum (200 cases)"),
    "p.floor_5_to_1": ("الحد المطلق (5 حالات لكل معلمة)",
                       "Absolute floor (5 cases per parameter)"),
    "p.per_path": ("القوة الإحصائية لكل مسار بنائي",
                   "Power for each structural path"),
    "p.axis_power": ("القوة الإحصائية (Power)", "Statistical power"),
    "p.notes": ("ملاحظات على الحساب", "Notes on the calculation"),
    "p.apply_n": ("استخدم هذا الحجم في النموذج", "Apply this N to the model"),
    "p.applied": ("تم ضبط حجم العينة على {n}", "Sample size set to {n}"),
    "p.computing": ("جارٍ حساب القوة الإحصائية وحجم العينة…",
                    "Computing power and sample size…"),
    "p.not_computed": (
        "اضغط «احسب حجم العينة» لتشغيل التحليل على النموذج بصيغته الحالية.",
        "Press “Compute sample size” to run the analysis on the model as it "
        "stands."),
    "p.unavailable": (
        "وحدة تحليل القوة الإحصائية غير متاحة في هذه النسخة، لذا تُعرض "
        "القواعد الإرشادية وحدها (10 حالات لكل معلمة مقدَّرة، و10 حالات لكل "
        "سؤال، والحد الأدنى عند كلاين وهو 200 حالة) دون منحنى القوة.",
        "The power analysis module is unavailable in this build, so only the "
        "rules of thumb are shown (10 cases per estimated parameter, 10 cases "
        "per item, and Kline's minimum of 200) with no power curve."),
    "p.failed": ("تعذّر إكمال تحليل القوة الإحصائية",
                 "The power analysis could not be completed"),
    "p.stale": (
        "تغيّر النموذج بعد إجراء هذا الحساب، والأرقام المعروضة تخص صيغته "
        "السابقة؛ أعد الحساب لتحديث الحجم الموصى به.",
        "The model has changed since this was computed, so the figures below "
        "describe its earlier form; run the calculation again to refresh the "
        "recommendation."),
    # ---- validation panel additions (dialog controls) ----------------- #
    "v.recheck": ("إعادة الفحص", "Re-check"),
    "v.filter": ("تصفية بالرمز أو بنص الملاحظة",
                 "Filter by code or message text"),
    "v.copy_report": ("نسخ التقرير كاملًا إلى الحافظة",
                      "Copy the whole report to the clipboard"),
    "v.copied": ("تم نسخ التقرير إلى الحافظة",
                 "The report was copied to the clipboard"),
    "v.no_match": ("لا توجد ملاحظات تطابق نص التصفية",
                   "No diagnostics match the filter"),
    "v.code": ("رمز الملاحظة", "Diagnostic code"),
    "v.severity.error": ("خطأ", "Error"),
    "v.severity.warning": ("تحذير", "Warning"),
    "v.severity.info": ("ملاحظة", "Note"),
    "v.unavailable": (
        "وحدة فحص النموذج (Validation) غير متاحة في هذه النسخة، فلا يمكن "
        "عرض ملاحظات على مواصفات النموذج الآن؛ راجع المواصفات يدويًا أو "
        "أعد تثبيت البرنامج.",
        "The validation module is unavailable in this build, so no "
        "diagnostics on the model specification can be listed. Review the "
        "specification by hand, or reinstall the application."),

    # ---- export dialog (appended) ------------------------------------- #
    "dlg.export.csv": ("ملف نصي مفصول بفواصل (CSV)",
                       "Comma-separated text file (CSV)"),
    "dlg.export.xlsx": ("مصنف إكسل (XLSX) يضم البيانات ومواصفات النموذج",
                        "Excel workbook (XLSX) with the data and the "
                        "specification"),
    "dlg.export.sav": ("ملف بيانات SPSS بصيغة sav مع تسميات المتغيرات والفئات",
                       "SPSS data file (.sav) with variable and value labels"),
    "dlg.export.options": ("خيارات التصدير", "Export options"),
    "dlg.export.decimals": ("عدد المنازل العشرية", "Decimal places"),
    "dlg.export.decimals.hint": (
        "تُقرَّب الأعمدة المتصلة إلى هذا العدد من المنازل في الملفات النصية؛ "
        "وأربع منازل تكفي لإعادة التحليل دون خسارة ملموسة في الدقة.",
        "Continuous columns are rounded to this many places in the text "
        "files; four places are enough to re-analyse the data with no "
        "practical loss of precision."),
    "dlg.export.stem": ("اسم الملف", "File name"),
    "dlg.export.stem.hint": (
        "جذر الاسم الذي تشترك فيه كل الملفات المصدَّرة، وتُضاف الامتدادات "
        "تلقائيًا؛ اقتصر على الحروف اللاتينية والأرقام والشرطات حتى تقرأه "
        "برامج مثل R وMplus دون مشكلات.",
        "The name stem every exported file shares; extensions are added "
        "automatically. Keep to Latin letters, digits, dashes and "
        "underscores so R and Mplus read it without trouble."),
    "dlg.export.open_folder": ("فتح مجلد الحفظ", "Open the destination folder"),
    "dlg.export.need_format": ("اختر صيغة واحدة على الأقل قبل التصدير.",
                               "Tick at least one format before exporting."),
    "dlg.export.need_directory": (
        "حدِّد مجلد الحفظ أولًا من زر الاستعراض.",
        "Choose a destination folder first, using the Browse button."),
    "dlg.export.ready": (
        "عدد الملفات التي ستُكتب في المجلد المحدَّد: {n}",
        "{n} file(s) will be written to the chosen folder."),
    "dlg.export.running": ("جارٍ كتابة الملفات…", "Writing the files…"),
    "dlg.export.no_data": (
        "لا توجد بيانات مولَّدة بعد؛ شغّل المحاكاة أولًا ثم أعد التصدير.",
        "There are no generated data yet; run the simulation first, then "
        "export."),
    "dlg.export.limited": (
        "وحدة التصدير (semsim.io.exporters) غير متاحة في هذه النسخة، فلا "
        "يمكن توليد مصنف إكسل أو ملف SPSS أو صيغتي lavaan وMplus؛ وسيُكتب "
        "ملف CSV فقط مباشرةً عبر pandas.",
        "The export module (semsim.io.exporters) is unavailable in this "
        "build, so no Excel workbook, SPSS file or lavaan and Mplus syntax "
        "can be produced; only a CSV is written, straight through pandas."),
}


# --------------------------------------------------------------------------- #
# Translator
# --------------------------------------------------------------------------- #


def _already_contains(primary: str, secondary: str) -> bool:
    """True when ``primary`` already carries the gist of ``secondary``.

    Compares the significant tokens -- words of three characters or more, minus
    bracketing -- so ``"...RMSEA"`` is recognised as already containing
    ``"Root mean square error of approximation (RMSEA)"`` only when every one of
    the latter's distinctive tokens is present.  An acronym counts on its own.
    """
    norm = primary.casefold()
    tokens = [w for w in re.split(r"[^\w\u0600-\u06FF]+", secondary) if len(w) >= 3]
    if not tokens:
        return False
    acronyms = [w for w in tokens if w.isupper() and w.isascii() and len(w) >= 2]
    if acronyms and all(a.casefold() in norm for a in acronyms):
        return True
    return all(w.casefold() in norm for w in tokens)


class Translator(QObject):
    """Holds the active language and notifies widgets when it changes."""

    language_changed = Signal(str)

    def __init__(self, language: str = ARABIC) -> None:
        super().__init__()
        self._language = language if language in LANGUAGES else ARABIC

    # -- state ------------------------------------------------------------ #

    @property
    def language(self) -> str:
        return self._language

    @property
    def is_rtl(self) -> bool:
        return self._language == ARABIC

    def set_language(self, language: str) -> None:
        if language not in LANGUAGES or language == self._language:
            return
        self._language = language
        self.language_changed.emit(language)

    def toggle(self) -> None:
        self.set_language(ENGLISH if self._language == ARABIC else ARABIC)

    # -- lookup ----------------------------------------------------------- #

    def __call__(self, key: str, **fmt: object) -> str:
        return self.t(key, **fmt)

    def t(self, key: str, **fmt: object) -> str:
        """Translate ``key`` into the active language.

        An unknown key returns ``"?key"`` rather than raising, so a typo shows
        up in the interface instead of taking a dialog down with it.
        """
        pair = STRINGS.get(key)
        if pair is None:
            return f"?{key}"
        text = pair[0] if self._language == ARABIC else pair[1]
        if not text:
            text = pair[1] or pair[0]
        if fmt:
            try:
                text = text.format(**fmt)
            except (KeyError, IndexError, ValueError):
                pass
        return text

    def both(self, key: str) -> str:
        """``"عربي (English)"`` -- used for headings where both terms help.

        Several Arabic entries already carry the English acronym inline
        (``"... RMSEA"``), and the English side often repeats it in brackets.
        Appending the other language there would read as a stutter, so the
        secondary term is dropped whenever its distinctive words are already
        present in the primary string.
        """
        pair = STRINGS.get(key)
        if pair is None:
            return f"?{key}"
        ar, en = pair
        if not ar or not en or ar == en:
            return ar or en
        primary, secondary = (ar, en) if self._language == ARABIC else (en, ar)
        if _already_contains(primary, secondary):
            return primary
        return f"{primary} ({secondary})"

    def enum(self, prefix: str, value: object) -> str:
        """Translate an enum member, e.g. ``enum("role", ConstructRole.MEDIATOR)``."""
        raw = getattr(value, "value", value)
        return self.t(f"{prefix}.{raw}")


#: Process-wide translator.  The UI uses this one; tests may build their own.
translator = Translator()


def tr(key: str, **fmt: object) -> str:
    """Module-level shortcut for ``translator.t``."""
    return translator.t(key, **fmt)


def set_language(language: str) -> None:
    translator.set_language(language)


def current_language() -> str:
    return translator.language


def is_rtl() -> bool:
    return translator.is_rtl


# --------------------------------------------------------------------------- #
# Catalogue hygiene (used by the test suite)
# --------------------------------------------------------------------------- #


def missing_translations() -> List[str]:
    """Keys whose Arabic or English side is empty."""
    return [k for k, (ar, en) in STRINGS.items() if not ar or not en]


def untranslated_keys() -> List[str]:
    """Keys whose two sides are byte-identical.

    A handful are legitimate -- a bare technical acronym reads the same in both
    languages -- so the test asserts a ceiling rather than zero.
    """
    return [k for k, (ar, en) in STRINGS.items() if ar == en]


def catalogue_size() -> int:
    return len(STRINGS)


__all__ = [
    "ARABIC", "ENGLISH", "LANGUAGES", "LANGUAGE_NAMES", "STRINGS",
    "Translator", "translator", "tr", "set_language", "current_language",
    "is_rtl", "missing_translations", "untranslated_keys", "catalogue_size",
]
