# Начални графици за експериментите с Instance3

И двата графика обхващат 20 медицински сестри и 14 дни. Каноничната оценка `custom-additive-v2.1` сумира наказателните точки по всички критерии. По-ниска стойност означава по-добър график.

## Произход и роля

- **Силен старт (10 384).** Графикът е получен на 9 септември 2026 г. чрез смесеноцелочислено линейно програмиране (MILP, SciPy/HiGHS). Това е най-добрият намерен график при достигане на лимита от 300 секунди, без доказана оптималност.
- **Слаб старт (60 621).** Графикът е получен на 22 септември 2026 г. в експеримента E2 чрез OR-Tools CP-SAT (seed 8, режим `critical_feasibility`). Решателят търси график, който удовлетворява критичните ограничения. Общото наказание е изчислено след генерирането.
- **Експериментална роля.** За всяко стартово условие сравняваните алгоритми получават един и същ фиксиран график и общ лимит на броя оценки. Двата старта позволяват да сравним подобренията при различно начално качество, като при двата критичното наказание е нула. Създаването и проверката на началния график са извън бюджета за търсене.

## Разбивка на наказанието

| Критерий | Силен старт | Слаб старт |
|---|---:|---:|
| Недостиг на персонал (`understaffing`) | 0 | 0 |
| Недопустими назначения на смени (`ineligible_shifts`) | 0 | 0 |
| Забранени последователности от смени (`forbidden_successions`) | 0 | 0 |
| Работа в задължителни почивни дни (`mandatory_days_off`) | 0 | 0 |
| Превишен максимум на поредните работни дни (`max_consecutive_work`) | 0 | 0 |
| Превишено максимално натоварване (`max_workload`) | 0 | 0 |
| Недостиг до минималното натоварване (`min_workload`) | 0 | 0 |
| Превишени квоти по вид смяна (`type_quota`) | 0 | 2 000 |
| Недостиг на поредни почивни дни (`min_consecutive_off`) | 2 400 | 36 800 |
| Уикенди над разрешения максимум (`max_weekends`) | 6 300 | 10 500 |
| Недостиг на поредни работни дни (`min_consecutive_work`) | 0 | 4 800 |
| Превишен праг за справедливост на натоварването (`fairness`) | 1 404 | 5 241 |
| Излишък на персонал (`overstaffing`) | 0 | 0 |
| Неспазени предпочитания (`preferences`) | 280 | 1 280 |
| **Общо** | **10 384** | **60 621** |

| Група критерии | Силен старт | Слаб старт |
|---|---:|---:|
| Критични (Critical) | 0 | 0 |
| Договорни (Contract) | 8 700 | 54 100 |
| Справедливост (Fairness) | 1 404 | 5 241 |
| Предпочитания и ефективност (Soft) | 280 | 1 280 |

| Измерени нарушения | Силен старт | Слаб старт |
|---|---:|---:|
| Смени над квотата по вид | 0 | 2 |
| Липсващи поредни почивни дни | 3 | 46 |
| Уикенди над разрешения максимум | 9 | 15 |
| Липсващи поредни работни дни | 0 | 12 |
| Медицински сестри над прага за справедливост | 18 | 17 |
| Неспазени предпочитания | 8 | 32 |
| Сумарно тегло на неспазените предпочитания | 14 | 64 |

Повторното оценяване с каноничния оценител възпроизведе общите оценки, разбивките и броячите от оригиналните записи. [Оценител](../nurse_rostering/evaluator.py), [входни данни](Instance3.txt)

## Графици по дни

`E` е ранна смяна, `D` е дневна, `L` е късна, а `Off` е почивен ден. Дните в таблиците са номерирани от 1.

### Силен старт

| Сестра | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Off | Off | Off | D | D | D | D | D | Off | Off | E | E | D | D |
| B | Off | D | D | D | D | Off | Off | E | L | L | Off | Off | L | L |
| C | Off | Off | Off | D | D | D | L | L | Off | Off | Off | L | L | L |
| D | Off | L | L | Off | Off | E | E | E | E | L | Off | Off | E | E |
| E | E | Off | Off | Off | E | E | E | Off | Off | E | E | E | E | E |
| F | Off | D | D | Off | Off | E | E | E | E | E | Off | Off | D | D |
| G | Off | E | E | Off | Off | E | E | E | Off | E | L | L | L | Off |
| H | D | Off | E | E | L | L | L | Off | Off | D | D | L | Off | Off |
| I | D | D | D | D | L | Off | Off | L | L | L | Off | Off | Off | E |
| J | E | E | Off | Off | Off | D | D | D | D | D | Off | Off | D | D |
| K | D | D | D | Off | Off | Off | Off | D | D | D | D | D | D | Off |
| L | L | L | Off | Off | Off | D | D | D | D | D | L | Off | Off | D |
| M | Off | Off | E | D | D | Off | Off | Off | E | E | D | L | L | L |
| N | Off | Off | D | L | L | L | L | Off | Off | Off | D | D | D | D |
| O | L | L | L | Off | Off | Off | Off | D | D | D | D | D | L | Off |
| P | L | Off | Off | E | Off | Off | E | Off | Off | L | Off | Off | Off | Off |
| Q | Off | Off | Off | L | L | Off | Off | D | Off | Off | Off | Off | D | Off |
| R | Off | Off | Off | E | D | D | D | Off | Off | Off | Off | Off | Off | Off |
| S | Off | E | L | Off | Off | Off | E | L | Off | Off | Off | Off | Off | Off |
| T | Off | Off | Off | E | E | D | D | Off | Off | Off | Off | Off | Off | Off |

SHA-256 отпечатък на графика 
`sha256:734bfa03e98880715e8a4dd964c0bb8ed23dbd872f4d492f14cc00e743f25a20`.

### Слаб старт

| Сестра | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | Off | Off | Off | Off | E | Off | E | E | D | Off | D | D | D | D |
| B | Off | L | Off | E | L | Off | Off | D | D | D | D | Off | L | L |
| C | Off | Off | Off | D | D | D | L | Off | L | L | Off | D | L | L |
| D | Off | Off | L | Off | L | L | L | Off | E | E | L | Off | E | E |
| E | E | Off | E | Off | Off | E | Off | E | E | E | E | E | Off | E |
| F | Off | Off | D | Off | D | D | D | D | Off | D | D | Off | D | D |
| G | Off | Off | D | D | Off | E | D | Off | D | D | D | L | Off | L |
| H | Off | L | L | Off | D | D | D | L | Off | E | Off | L | Off | E |
| I | Off | E | D | D | L | L | Off | D | Off | L | Off | L | L | Off |
| J | Off | E | Off | D | D | Off | E | E | Off | E | E | Off | D | D |
| K | Off | E | E | Off | Off | E | E | Off | E | D | D | D | D | Off |
| L | D | D | Off | Off | Off | D | D | D | L | L | Off | L | L | Off |
| M | L | Off | E | E | E | E | E | L | Off | Off | Off | E | D | Off |
| N | D | D | D | L | Off | D | L | L | Off | L | L | Off | Off | Off |
| O | L | Off | D | Off | D | D | D | D | D | D | Off | Off | Off | D |
| P | E | D | Off | E | L | Off | Off | Off | Off | Off | Off | Off | Off | Off |
| Q | D | D | Off | D | Off | Off | Off | Off | Off | Off | Off | Off | L | Off |
| R | Off | Off | Off | E | Off | Off | E | E | Off | Off | Off | Off | E | Off |
| S | L | L | L | L | Off | Off | Off | Off | Off | Off | Off | Off | Off | Off |
| T | Off | Off | Off | Off | Off | Off | E | D | Off | Off | Off | Off | D | D |

SHA-256 отпечатък на графика 
`sha256:392555f39b041013c10040e626eba013fe98bc15be801eef4bff33be4b7d9cf1`.
