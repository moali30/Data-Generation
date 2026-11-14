<div align="right">

# محرك محاكاة بيانات النمذجة بالمعادلات البنائية

**مختبر افتراضي لتوليد بيانات تحاكي استجابات البشر الحقيقية**

</div>

# SEM Data Simulation Engine

*[العربية](#نظرة-عامة) · [English](#overview)*

A desktop application for generating structural-equation-model data that
behaves like real survey responses — skewed, categorical, contaminated, and
imperfectly fitting — so a researcher can test a model before collecting
anything.

![model specification](docs/screenshots/stage1.png)

---

<div dir="rtl" align="right">

## نظرة عامة

في العلوم الإنسانية والاجتماعية والسلوكية نادرًا ما تكون البيانات مثالية؛ فهي
تتّسم بالتعقيد والتداخل والانحراف عن التوزيعات الطبيعية. يتيح هذا البرنامج
للباحثين بناء **مختبر افتراضي** لتوليد بيانات تحاكي استجابات البشر الحقيقية في
الاستبيانات، ممّا يسمح باختبار دقّة النماذج النظرية، وتقييم كفاءة الخوارزميات
الإحصائية، وإثبات فرضيات محددة بقوة إحصائية محكمة — قبل جمع البيانات الفعلية
أو لأغراض دراسات المحاكاة المتقدمة (Monte Carlo Simulations).

### المراحل الست

| # | المرحلة | ما تفعله |
|---|---------|----------|
| ١ | **بناء مواصفات النموذج** | المتغيرات الكامنة وأبعادها وأسئلتها، والنماذج الهرمية من الدرجة الثانية، وتصنيف الأدوار (مستقل، تابع، وسيط، معدِّل) وشبكة المسارات |
| ٢ | **محاكاة تعقيدات الواقع** | التحميلات المتقاطعة، والتغاير بين أخطاء القياس، وعامل طريقة القياس المشترك |
| ٣ | **توليد البيانات والتوزيعات** | نماذج العتبات لمقاييس ليكرت، والتحكم الكامل في الالتواء والتفلطح، وحقن التشويش العشوائي |
| ٤ | **تحليل القوة وحجم العينة** | اقتراح حجم العينة الأمثل استنادًا إلى درجات حرية النموذج |
| ٥ | **معايرة الدلالة وجودة التوفيق** | استهداف كل مسار ليكون دالًا أو غير دال، وضبط مؤشرات التوفيق على المستوى المطلوب |
| ٦ | **التقييم واستخراج المؤشرات** | ألفا كرونباخ والثبات المركب و AVE والصدق التمايزي و RMSEA و CFI و TLI و SRMR |

### ما يميّز هذا البرنامج

- **نماذج العتبات لا التقريب البسيط.** تحويل المتغير الكامن المتصل إلى استجابة
  فئوية يتم عبر عتبات محسوبة من نِسب الفئات المستهدفة، لا بتقريب رقم عشري —
  لأن التقريب يشوّه التوزيع ويُفسد الارتباطات.
- **الالتواء والتفلطح بطريقة Vale-Maurelli.** تتحقق القيم المطلوبة على مستوى كل
  سؤال مع الحفاظ على مصفوفة الارتباط المستهدفة في الوقت نفسه.
- **هندسة عكسية حقيقية لجودة التوفيق.** يستخدم البرنامج طريقة
  Cudeck & Browne (1992) التي تَحقن خطأ نموذج بمقدار محسوب **مع إبقاء معالم
  النموذج التي حددتها هي نقطة النهاية الصغرى بالضبط** — وليس مجرد إضافة ضوضاء.
- **حلقة معايرة مغلقة.** بعد التوليد يُقدَّر النموذج فعليًا، وتُقارَن مؤشرات
  التوفيق المتحققة بالمستهدفة، ويُعاد الضبط. وسجل المعايرة معروض كاملًا، فالتعديل
  مرئي لا مخفي.
- **تفاعل كامن حقيقي.** حاصل ضرب متغيرين كامنين لا يمكن تمثيله في مصفوفة تغاير،
  لذا يتحول البرنامج تلقائيًا إلى توليد درجات المتغيرات الكامنة عند وجود تعديل.
- **واقعية الاستجابة البشرية.** مستجيبون غير مبالين (خط مستقيم أو إجابات
  عشوائية)، وقيم شاذة مقيَّدة بمدى المقياس، وفقد عشوائي مشروط (MAR).
- **مجتمع واقعي لا نموذج مثالي.** لا تتساوى في البيانات الحقيقية متوسطات
  الأسئلة ولا انحرافاتها ولا تشبعاتها، ولا تأتي المسارات أرقامًا مدوّرة. لذا
  يسحب البرنامج مجتمعًا حول نموذجك: لكل متغير مستوى خاص على المقياس، ولكل سؤال
  صعوبة وتشتت خاصان (كما في نموذج الاستجابة المتدرجة لـ Samejima)، وتتفاوت
  التشبعات والمسارات قليلًا حول القيم المخططة دون أن تتغير إشارتها أو دلالتها
  المطلوبة. والأسئلة معكوسة الصياغة تُجاب بعكس توزيع متغيرها وبتشبع أضعف قليلًا،
  وتظهر بعض الإجابات عند طرفي المقياس في كل سؤال. وتُسحب الفئات الديموغرافية
  عشوائيًا بالنسب المطلوبة افتراضيًا، فتتفاوت أعدادها كما في عينة حقيقية.
- **فروق حقيقية بين الفئات.** لمتغير المقارنة تحدد على أي متغير كامن تختلف
  فئاته، وبأي حجم (d لكوهين أو مربع إيتا)، وأي فئة أعلى، وهل الفرق دال. يُوزَّع
  المستجيبون على الفئات حسب إجاباتهم مع الاحتفاظ بعدد كل فئة، فتظهر الفروق في
  اختبار t وتحليل التباين دون أن تتغير الإجابات أو نتائج النموذج.
- **ارتباط بين المتغيرات الديموغرافية.** تربط متغيرين يسيران معًا في
  العينات الحقيقية، كالعمر وسنوات الخبرة، بقوة تحددها بمعامل كرامر V. تُقطع
  فئات كل متغير من درجة كامنة مرتبطة بدرجات المتغيرات الأخرى (رابطة جاوس)،
  فيحتفظ كل متغير بنسب فئاته ويظهر الارتباط في اختبار كاي تربيع.
- **تركيبات مستحيلة أو نادرة.** لا أحد أقل من 20 سنة يحمل الدكتوراه، ولا
  موظف سفارة في سن المراهقة. تحدد فئات من متغيرين وتجعل كل تركيبة بينها
  مستحيلة أو نادرة أو شائعة، فتُكتب كل المتغيرات المترابطة جدولًا مشتركًا
  واحدًا يُضبط بالتوفيق التناسبي التكراري (Deming & Stephan, 1940) على نسب كل
  متغير وعلى قوة كل ارتباط، والخلايا المستحيلة تبقى صفرًا حتى بعد توزيع
  الفروق بين الفئات. وقالب الذكاء الاصطناعي يكتب هذه القواعد من معاني الفئات.
- **نسب ديموغرافية غير مطابقة للتقدير المدوّر.** النسب التي يكتبها الباحث
  تقديرات (60/40)، ومجتمع العينة لا يطابقها تمامًا، لذا تتفاوت نسب المجتمع
  حولها قليلًا (توزيع ديريشليه) ما لم تكن الحصص دقيقة.
- **أسلوب إجابة لكل مستجيب.** يأخذ كل مستجيب ميلًا ثابتًا في كل الأسئلة:
  إلى الطرفين أو إلى المنتصف، وإلى الموافقة أيًّا كانت صياغة العبارة
  (Baumgartner & Steenkamp, 2001)، فيضيف ذلك تباين الطريقة الصغير الذي
  تحمله البيانات المجموعة فعلًا.
- **مستجيبون غير مبالين يحذفهم الباحث.** يضم الملف نسبة من الاستجابات
  المعطاة دون قراءة (5% افتراضيًا): نفس الإجابة لكل الأسئلة، أو من منتصف
  الاستبيان، أو إجابات عشوائية (Meade & Craig, 2012; Curran, 2016).
  تُضاف فوق حجم العينة في صفوف متفرقة، وتتحقق كل النتائج المخططة على
  العينة بعد حذفها، ويذكر البرنامج أرقام صفوفها.
- **جودة مستهدفة لـ AMOS ولـ SmartPLS.** تختار مستوى «مقبول» أو «جيد» أو
  «ممتاز» لـ CB-SEM ولـ PLS-SEM، فيعدّل البرنامج تشبعات الأسئلة في المجتمع
  ومقدار سوء المطابقة حتى تعدّي البيانات معايير المستوى (التشبعات، ألفا، CR
  وrho_A وrho_C، AVE، فورنيل-لاركر، HTMT، VIF، ومؤشرات المطابقة)
  (Hair et al., 2019; Henseler et al., 2015)، دون أن يمس المسارات المخططة.
  التشبعات تبقى متفاوتة وتحت سقف واقعي، وما تقرره خطة النموذج نفسها يُعرض
  بسببه وطريقة إصلاحه بدل أن يُفرض.
- **تحليل PLS-SEM كامل.** بعد كل تشغيل: التشبعات والأوزان ودلالتها
  بالبوتستراب، ألفا وrho_A وrho_C وAVE، فورنيل-لاركر وHTMT وحده العلوي
  وHTMT2، التشبعات المتقاطعة، VIF الخارجي والداخلي، المسارات وf²، R² وQ²،
  PLSpredict، الآثار غير المباشرة والكلية، SRMR وd_ULS وd_G وNFI وrms_theta،
  VIF التداخل الكامل وGoF، مع متغيرات الدرجة الثانية والتفاعل.

### التشغيل

</div>

```bash
pip install -r requirements.txt
python -m semsim
```

```bash
python -m semsim --lang en --theme dark --example messy_reality
```

<div dir="rtl" align="right">

### بناء ملف تنفيذي لويندوز

</div>

```bat
packaging\build_windows.bat
```

<div dir="rtl" align="right">

ينتج `dist\SEMSimulator.exe` — ملف واحد مستقل لا يحتاج تثبيت Python على جهاز
المستخدم. السكربت يبني بيئة نظيفة ويشغّل مجموعة الاختبارات قبل البناء، ويختبر
الملف الناتج بعده.

</div>

---

## Overview

In the human, social and behavioural sciences, data is rarely clean. It is
complex, overlapping, and departs from normality in ways that matter. This
application lets a researcher build a **virtual laboratory**: generate data
that behaves the way real questionnaire responses behave, so a theoretical
model can be tested, an estimator's performance assessed, and a hypothesis
powered properly — before a single respondent is recruited, or as the basis of
a Monte Carlo study.

### The six stages

| # | Stage | What it does |
|---|-------|--------------|
| 1 | **Model specification** | Latent variables, their dimensions and items; second-order constructs; roles (independent, dependent, mediator, moderator) and the path network |
| 2 | **Complex realities** | Cross-loadings, correlated measurement errors, a common method factor |
| 3 | **Distributions and generation** | Threshold models for Likert scales, full control of skewness and kurtosis, noise injection |
| 4 | **Power and sample size** | Recommend N from the model's degrees of freedom |
| 5 | **Significance and fit targeting** | Aim each path at significance or at null; land the fit indices on a chosen level |
| 6 | **Validation and output** | Cronbach's alpha, CR, AVE, discriminant validity, RMSEA, CFI, TLI, SRMR |

### What makes it different

- **Threshold models, not rounding.** Turning a continuous latent response into
  a category uses cut points derived from the intended category proportions.
  Rounding a decimal distorts the distribution and attenuates the correlations.
- **Vale & Maurelli (1983) non-normality.** Each item lands on its requested
  skewness and kurtosis while the whole matrix lands on its target
  correlations.
- **Genuine reverse engineering of fit.** Model error is injected by the method
  of Cudeck & Browne (1992), which perturbs the covariance matrix by a computed
  amount **while keeping your specified parameters as the exact minimiser**.
  That is not the same as adding noise, and the difference shows up the moment
  anyone refits the model.
- **A closed calibration loop.** After generating, the model is actually
  estimated, the realised fit indices are compared against the targets, and the
  injected discrepancy is rescaled. The calibration log is shown in full, so
  the adjustment is auditable rather than hidden.
- **Real latent interactions.** The product of two latent variables has no
  expression in a covariance matrix, so the engine switches to simulating the
  latent scores themselves when the model contains a moderation.
- **Human response realism.** Careless respondents (straight-lining or random
  clicking), outliers clipped to the legal response range, and MAR missingness
  driven by an observed score.
- **A realistic population, not a textbook one.** In real data no two items
  share a mean, a spread or a loading, and no path is a round number. The
  engine draws one population around your model: each construct gets its own
  level on the scale, each item its own difficulty and spread (as in
  Samejima's graded response model), and loadings and paths scatter a little
  around the planned values without changing sign or the requested
  significance. Reverse-worded items are answered as the mirror image of their
  construct and load a little more weakly, and every item gets a few answers
  at both ends of the scale. Demographic categories are drawn at random with
  the requested shares by default, so their counts vary the way a real
  sample's do.
- **Real group differences.** For a comparison variable you set which
  constructs its groups differ on, by how much (Cohen's d or eta squared),
  which group scores highest and whether the difference is significant.
  Respondents are placed in groups by their answers, each group keeping its
  size, so the t-test and ANOVA show the differences while the answers and
  the model results stay exactly as they were.
- **Associated demographics.** Link two variables that go together in real
  samples, such as age and years of experience, at a Cramér's V you set.
  Each variable's categories are cut from a latent score correlated with
  the others' (a Gaussian copula), so every variable keeps its shares and
  the chi-square test shows the link.
- **Impossible and rare combinations.** Nobody under 20 holds a doctorate
  and no teenager works at an embassy. Mark categories of two variables and
  make every combination of them impossible, rare or common; each group of
  linked variables becomes one joint table, raked by iterative proportional
  fitting (Deming & Stephan, 1940) to every variable's shares and every
  association's strength. Impossible cells stay empty, even after the
  groups are regrouped for planned differences, and the AI template writes
  these rules from what the categories mean.
- **Shares that are not the round guesses.** The shares a researcher plans
  are guesses (60/40), and the population a sample comes from never matches
  them exactly, so its shares scatter a little around them (a Dirichlet
  draw) unless quotas are exact.
- **Respondent answering styles.** Each respondent keeps one tendency
  across all the items: towards the ends or the middle of the scale, and
  towards agreeing whatever the wording (Baumgartner & Steenkamp, 2001),
  adding the small method variance collected data carry.
- **Careless respondents to screen out.** The file holds a share of
  responses given without reading (5% by default): one answer repeated
  from the start or part-way through, or random answers (Meade & Craig,
  2012; Curran, 2016). They come on top of the sample at scattered rows,
  every planned result holds once they are removed, and the program
  says which rows they are.
- **Quality targets for AMOS and SmartPLS.** Choose Acceptable, Good or
  Excellent for CB-SEM and for PLS-SEM, and the program moves each item's
  population loading and the injected misfit until the data pass that
  level (loadings, alpha, CR, rho_A, rho_C, AVE, Fornell-Larcker, HTMT,
  VIF and the fit indices) (Hair et al., 2019; Henseler et al., 2015),
  without touching the planned paths. Loadings stay uneven and below a
  realistic ceiling, and what the planned model itself decides is reported
  with its reason and fix instead of being forced.
- **A full PLS-SEM assessment.** After every run: outer loadings and
  weights with bootstrap significance, alpha, rho_A, rho_C, AVE,
  Fornell-Larcker, HTMT with its bootstrap upper bound and HTMT2,
  cross-loadings, outer and inner VIF, paths and f², R² and Q², PLSpredict,
  indirect and total effects, SRMR, d_ULS, d_G, NFI, rms_theta,
  full-collinearity VIF and GoF, with second-order constructs and
  interactions.

### Running it

```bash
pip install -r requirements.txt
python -m semsim                       # Arabic interface, light theme
python -m semsim --lang en --theme dark --example messy_reality
python -m semsim --list-examples
```

### Building a Windows executable

```bat
packaging\build_windows.bat
```

Produces a standalone `dist\SEMSimulator.exe` that needs no Python on the
target machine. The script builds in a clean virtual environment, runs the
test suite before building, and smoke-tests the result afterwards.

---

## Architecture

```
semsim/core/        model specification, compilation to LISREL matrices, validation
semsim/generation/  Fleishman, Vale-Maurelli, threshold models, noise, the engine
semsim/analysis/    ML/ULS/DWLS estimation, fit indices, reliability, polychoric, PLS-SEM
semsim/power/       MacCallum close-fit power, Satorra-Saris, Monte Carlo
semsim/targeting/   Cudeck-Browne model error, significance plans, quality targets, calibration
semsim/io/          project files, CSV/XLSX/SPSS export, lavaan and Mplus syntax, HTML report
semsim/ui/          PySide6 interface: six stage pages, path diagram, bilingual
```

`docs/ARCHITECTURE.md` carries the published signature and the exact algebra of
every module. Only `semsim.ui` imports PySide6; everything else is headless and
testable.

### Design rules the code actually follows

- Every stochastic function takes an explicit `numpy.random.Generator`. There
  is no global `np.random` call anywhere. The same seed always reproduces the
  same dataset, which is a product feature, not an implementation detail.
- Loadings and path coefficients are **completely standardised** values. The
  compiler derives the implied residual variances so every latent and every
  item has unit total variance, which is what makes "set this path to 0.30"
  mean what a researcher expects.
- Errors a user caused raise `SemSimError` with both an English and a genuinely
  idiomatic Arabic message. A singular matrix never reaches the interface as a
  raw traceback.
- Numbers, identifiers, matrices and model syntax stay left-to-right even in
  the Arabic interface. A correlation matrix read right-to-left is a different
  matrix.

## Interoperability

Every simulated dataset can be exported as CSV, XLSX or SPSS `.sav` with
variable and value labels, alongside ready-to-run **lavaan** syntax for R and
**Mplus** syntax, both generated from the same specification — so the model you
simulated is the model you re-estimate.

## References

- Baumgartner, H., & Steenkamp, J.-B. E. M. (2001). Response styles in
  marketing research: A cross-national investigation. *Journal of
  Marketing Research, 38*, 143–156.
- Browne, M. W., & Cudeck, R. (1993). Alternative ways of assessing model fit.
- Cohen, J. (1988). *Statistical Power Analysis for the Behavioral
  Sciences* (2nd ed.). Erlbaum.
- Cramér, H. (1946). *Mathematical Methods of Statistics*. Princeton
  University Press.
- Curran, P. G. (2016). Methods for the detection of carelessly invalid
  responses in survey data. *Journal of Experimental Social Psychology,
  66*, 4–19.
- Cudeck, R., & Browne, M. W. (1992). Constructing a covariance matrix that
  yields a specified minimizer and a specified minimum discrepancy function
  value. *Psychometrika, 57*, 357–369.
- Fornell, C., & Larcker, D. F. (1981). Evaluating structural equation
  models with unobservable variables and measurement error. *Journal of
  Marketing Research, 18*, 39–50.
- Fleishman, A. I. (1978). A method for simulating non-normal distributions.
  *Psychometrika, 43*, 521–532.
- Deming, W. E., & Stephan, F. F. (1940). On a least squares adjustment
  of a sampled frequency table when the expected marginal totals are
  known. *Annals of Mathematical Statistics, 11*, 427–444.
- Embretson, S. E., & Reise, S. P. (2000). *Item Response Theory for
  Psychologists*. Erlbaum.
- Hair, J. F., Risher, J. J., Sarstedt, M., & Ringle, C. M. (2019). When
  to use and how to report the results of PLS-SEM. *European Business
  Review, 31*, 2–24.
- Henseler, J., Ringle, C. M., & Sarstedt, M. (2015). A new criterion for
  assessing discriminant validity in variance-based structural equation
  modeling. *Journal of the Academy of Marketing Science, 43*, 115–135.
- Hu, L., & Bentler, P. M. (1999). Cutoff criteria for fit indexes in
  covariance structure analysis. *Structural Equation Modeling, 6*, 1–55.
- Lohmöller, J.-B. (1989). *Latent Variable Path Modeling with Partial
  Least Squares*. Physica.
- MacCallum, R. C., & Tucker, L. R. (1991). Representing sources of error in
  the common-factor model. *Psychological Bulletin, 109*, 502–511.
- MacCallum, R. C., Browne, M. W., & Sugawara, H. M. (1996). Power analysis and
  determination of sample size for covariance structure modeling.
  *Psychological Methods, 1*, 130–149.
- Nelsen, R. B. (2006). *An Introduction to Copulas* (2nd ed.). Springer.
- Meade, A. W., & Craig, S. B. (2012). Identifying careless responses in
  survey data. *Psychological Methods, 17*, 437–455.
- Muthén, L. K., & Muthén, B. O. (2002). How to use a Monte Carlo study to
  decide on sample size and determine power.
- Samejima, F. (1969). Estimation of latent ability using a response pattern
  of graded scores. *Psychometrika Monograph Supplement, 34*(4, Pt. 2).
- Satorra, A., & Saris, W. E. (1985). Power of the likelihood ratio test in
  covariance structure analysis. *Psychometrika, 50*, 83–90.
- Shmueli, G., Sarstedt, M., Hair, J. F., Cheah, J.-H., Ting, H.,
  Vaithilingam, S., & Ringle, C. M. (2019). Predictive model assessment in
  PLS-SEM: Guidelines for using PLSpredict. *European Journal of
  Marketing, 53*, 2322–2347.
- Vale, C. D., & Maurelli, V. A. (1983). Simulating multivariate nonnormal
  distributions. *Psychometrika, 48*, 465–471.

## Licence

MIT.
