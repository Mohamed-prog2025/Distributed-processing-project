# شرح شغل أمير — Monte Carlo Distributed (للمناقشة)

## 1) الفكرة في جملتين
بدر عمل Sequential و Multi-core. أنا ضفت الطريقة التالتة: **Dask Distributed**، وبنفس الحسابات بالظبط (باستدعي دوال بدر ومبغيرش فيها حاجة)، عشان المقارنة تبقى عادلة.

## 2) الملفات
- `MonteCarlo_Badr/` ← شغل بدر زي ما هو (ما اتغيرش ولا حرف).
- `MonteCarlo_Amir/monte_carlo_amir.py` ← شغلي. أي سطر عليه `[BADR]` يبقى بتاع بدر (بنستورده بس)، وأي سطر `[AMIR]` يبقى بتاعي.
- النتايج بتتحفظ في `MonteCarlo_Amir/results_amir/` (CSV + رسومات). كل عمود فيها اسمه فيه `badr` أو `amir`.

## 3) التشغيل
```
pip install numpy pandas matplotlib psutil "dask[distributed]"
cd MonteCarlo_Amir
python monte_carlo_amir.py --quick     # نسخة سريعة، شغّلها الأول
python monte_carlo_amir.py             # التجارب الكاملة (كام دقيقة)
python monte_carlo_amir.py --mode distributed --sims 1000000 --chunk 50000 --workers 4
```

## 4) الـ 5 مهام وفين هما في الكود
| المهمة | الدالة / القسم | بتعمل إيه |
|---|---|---|
| 1. Monte Carlo Distributed | `run_distributed` | تقسم الشغل لـ chunks (دالة بدر)، تبعتهم لـ Dask، تجمع النتايج، تحسب المقاييس (دالة بدر) |
| 2. Integration | `run_simulation` | الـ user يختار `sequential / multicore / distributed` والنظام ينفّذ ويرجّع نفس شكل النتيجة (الـ GUI يستدعيها) |
| 3. Performance Testing | `MemoryMonitor`, `amir_measurements`, `combine_rows` | الوقت، Speedup، Efficiency، الذاكرة، Worker Utilization |
| 4. Chunk Size Experiment | `run_experiments` | نفس أحجام بدر (100 / 1,000 / 10,000 / 50,000) على Dask |
| 5. المقارنة | `comparison_table`, `make_charts`, `print_conclusions` | جدول + 5 رسومات + استنتاجات مكتوبة |

## 5) شرح `run_distributed` خطوة خطوة
1. `generate_chunk_tasks` (بدر): بتقسم N محاكاة لمهام، كل مهمة (حجمها + seed).
2. `client.map(timed_chunk_task, tasks, pure=False)`: بنبعت كل المهام للـ Scheduler، وهو بيدّيها للـ Workers الفاضيين (ده dynamic scheduling).
3. `client.gather(futures)`: بنستنى ونجمع النتايج بنفس الترتيب.
4. `_result` (بدر): بتضم الـ chunks وتحسب Average Return و Probability of Loss و VaR و Expected Shortfall.
5. بنحسب Worker Utilization = (مجموع وقت شغل الـ workers) ÷ (عدد الـ workers × الوقت الكلي).

`timed_chunk_task` بس بتنادي `process_chunk_task` بتاعة بدر وتسجّل اسم الـ worker والوقت. الحسابات نفسها.

## 6) القوانين
- **Speedup** = وقت Sequential ÷ وقت الطريقة
- **Efficiency** = Speedup ÷ عدد الـ Workers
- **Memory** = أعلى ذاكرة للبرنامج + كل العمليات الفرعية (workers) أثناء التشغيل
- **Worker Utilization** = نسبة الوقت اللي الـ workers كانوا فيه بيحسبوا فعلًا

## 7) ليه النتايج مضمونة صح؟
نفس الـ seeds ونفس الدوال ⇒ الأرقام العشوائية متطابقة. الاختبار `correctness_tests_distributed` بيتأكد إن Distributed = Sequential **بالظبط** (`np.array_equal`) في 6 حالات (chunks مش متساوية، worker واحد، workers أكتر من chunks، حجم صغير، و10 مليون).

## 8) أسئلة متوقعة من المعيدة
- **الفرق بين Multi-core و Distributed؟** Multi-core = عمليات على نفس الجهاز بدون Scheduler. Dask = Scheduler + Workers بيتواصلوا عبر network (هنا على نفس الجهاز، بس نفس الفكرة تشتغل على أجهزة كتير).
- **ليه Distributed ممكن يطلع أبطأ في الأحجام الصغيرة؟** تكلفة الـ Scheduler وإرسال المهام وإرجاع النتايج أكبر من الحساب نفسه. ده نتيجة علمية مش خطأ.
- **ليه chunk صغير بطيء؟** مهام كتير ⇒ overhead كتير (10,000 مهمة للمليون عند chunk=100).
- **ليه chunk كبير مش دايمًا أحسن؟** عدد مهام قليل ⇒ ممكن workers تفضل فاضية (Utilization ينزل) ومفيش load balancing.
- **هل زيادة الـ workers بتحسّن؟** مش دايمًا؛ لو الجهاز عنده cores قليلة أو الشغل صغير، الـ overhead بياكل المكسب.
- **ليه startup بتاع Dask مش محسوب في الوقت؟** الـ cluster بيشتغل مرة واحدة ويتستخدم لتجارب كتير (زي أي نظام distributed حقيقي). بنسجّل وقته لوحده في `cluster_startup.csv`. بدر وقت الـ ProcessPool عنده داخل القياس، ودي نقطة ممكن تتذكر في النقاش.

## 9) ملاحظات مهمة
- قارن دايمًا على **نفس الجهاز**: السكريبت بيعيد تشغيل Sequential و Multi-core (بدالّات بدر) على جهازك، فالجدول عادل. أرقام ملفات بدر القديمة اتعملت على جهازه، فمتتخلطش معاها مباشرة.
- على Windows لازم الكود يتشغّل كـ `python monte_carlo_amir.py` (فيه `if __name__ == "__main__"` ضروري لـ Dask).
- لو الـ dashboard بتاع Dask اشتغل (عادةً `hhttp://localost:8787`) تقدر تعرضه للمعيدة وقت التجربة (محتاج `bokeh`).
