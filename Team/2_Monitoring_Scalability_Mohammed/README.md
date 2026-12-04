# جزء محمد: Monitoring, Load Balancing & Scalability

## التشغيل
```bash
pip install -r requirements.txt
python -m pytest -q
python run_experiments.py scalability
python run_experiments.py balance --mode dask --workers 4
python run_experiments.py failure --workers 4
```
من غير Dask: زوّد `--modes multicore` في scalability، واستخدم `--mode multicore` في balance. تجربة failure محتاجة Dask.

كل النتائج بتتحفظ في فولدر `results/` (ملفات CSV وصور). استخدم `--out` لو عايز فولدر مختلف.

## المطلوب منك وفين اتعمل
| المهمة | الملف |
|---|---|
| Dask Monitoring | `monitoring.py` (`dask_probe`) + الـ dashboard على المنفذ 8787 في تجربة الفشل |
| Worker Monitoring | `monitoring.py`: ‏CPU و RAM وعدد الـ workers والمهام المكتملة والفاشلة |
| Load Balancing | `load_balancing.py` |
| Scalability Experiment | `scalability.py` |
| Worker Timeline Data | `*_timeline.csv` و `*_timeline.png` |
| Worker & Monitoring Data | `*_resources.csv` و `*_workers.csv` و `*_events.csv` |
| التعاون مع بسملة | أحداث `worker_lost` / `worker_joined` و `rescheduled_tasks()` |

## الربط مع الفريق
**بدر (Monte Carlo):** بدّل `demo_workload.py` بالكود بتاعه (ده مؤقت للتجربة بس). المطلوب دالة على مستوى الملف تاخد chunk وترجّع نتيجة، وقائمة مهام بالشكل `(task_id, التكلفة, arguments)`. التكلفة = عدد المحاكاات في الـ chunk. لو دالته بترجّع NumPy arrays لازم تتعدل مقارنة `results != expected` في `scalability.py` و `results == expected` في `run_experiments.py`.

**جودي (Execution Engine / Scheduling):** لو هنستخدم الـ engine بتاعها بدل `backends.py`:
```python
monitor = Monitor(mode, n_workers, total_tasks, probe=dask_probe(client)).start()
future = client.submit(timed_call, func, task_id, args)
value, record = future.result()
monitor.task_done(record)          # أو monitor.task_failed(task_id, error)
monitor.stop()
```
في sequential و multiprocessing شيل `probe`.

**الواجهة (GUI):** شغّل `backend.run(..., on_monitor=...)` في thread منفصل، واقرأ `monitor.status()` كل نص ثانية. دالة `timeline_figure(monitor)` بترجّع رسمة matplotlib.

**بسملة (Fault Tolerance):** استخدم `strategy="auto"`. المهام المربوطة بـ worker معين (`contiguous` / `lpt`) مش هتتنقل لو الـ worker وقع، والتشغيل هيفضل مستني. `kill_one_worker` في `run_experiments.py` أداة اختبار بسيطة، وتجربتها هي ممكن تحل محلها.

## شرح للتقرير والمناقشة
- **Load imbalance** = أطول وقت شغل ÷ متوسط وقت الشغل − 1. صفر يعني توازن كامل.
- **Utilization** = مجموع وقت الشغل ÷ (عدد الـ workers × الوقت الكلي).
- **قبل (contiguous):** كل worker ياخد نفس *عدد* المهام بالترتيب، حتى لو أحجامها مختلفة.
- **بعد (LPT):** نرتب المهام من الأكبر للأصغر، وكل مهمة تروح للـ worker الأقل حِملًا.
- تجربة التوازن بتستخدم chunks **غير متساوية عن قصد** عشان المشكلة تبان. لو الـ chunks متساوية والأجهزة متشابهة، الفرق هيكون صغير جدًا. اذكر ده في التقرير.
- **Speedup** = T(1) / T(n)، و **Efficiency** = Speedup / n.
- زيادة الـ workers عن عدد الأنوية مش بتسرّع، لأنهم بيتقاسموا نفس المعالج.
- المسائل الصغيرة ممكن تبقى أبطأ بالتوازي، لأن تكلفة إرسال المهام وتجميعها أكبر من الحساب.

## النتايج المرفقة
- `results/` و `results_500k/` طالعين بالكود **المؤقت** (`demo_workload.py`)، فلازم تتعاد بعد تركيب كود Monte Carlo الحقيقي.
- الجهاز: Windows، ‏10 أنوية فعلية و 12 منطقية، RAM حوالي 34 GB، ‏Python 3.11.9.
- `results_500k/` بـ chunk حجمه 500 ألف، و `results/scalability.csv` بـ 50 ألف.
- كل حالة في الـ scalability والـ balance ليها تشغيلة تسخين مش محسوبة، وبعدها متوسط 3 تشغيلات.

## حدود القياس
- المراقبة كانت شغالة أثناء القياس، وفي فحص على Dask زودت الوقت حوالي 15% في المتوسط.
- ملفات `*_per_worker.csv` بتوصف آخر تشغيلة بس، و `load_balancing.csv` متوسط التشغيلات.
- `overhead_s` تقدير: الوقت الكلي − وقت أكتر worker اشتغل (إرسال وجدولة وتجميع وانتظار).
- RAM = مجموع RSS للبرنامج وعملياته، فالذاكرة المشتركة ممكن تتحسب أكتر من مرة.
- CPU: ‏100% يعني نواة واحدة كاملة. القراءة في التشغيلات القصيرة جدًا مش دقيقة.
- المراقبة بتاخد عينة كل 0.1 ثانية تقريبًا، فقائمة المهام اللي كانت على الـ worker الواقع هي حسب آخر عينة.
