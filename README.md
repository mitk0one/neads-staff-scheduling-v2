# NEADS – изготвяне на графици за персонал (версия 2)

Програмен код към дисертационния труд „Автоматизация на управленски решения от оперативно ниво чрез самоусъвършенстващи се модели“ (Димитър Любчев, УНСС, катедра „Управление“), подраздел 21.2.

## Задача

Даден е готов график за 20 служители за 14 дни. Той се подобрява стъпка по стъпка, като на всяка стъпка се избира едно от 16 действия, което променя част от графика. Качеството се измерва с наказателни точки: колкото по-малко са, толкова по-добър е графикът.

Сравняват се четири начина за избор на действие:

- **равновероятен избор** (Uniform ALNS);
- **избор според натрупания резултат** (ALNS);
- **избор според състоянието на графика** чрез линеен модел (LinUCB);
- **NEADS**: невронна мрежа, обучена чрез невроеволюция (в кода: Custom NEAT).

Използват се данните Instance3 от *Shift Scheduling Benchmark Instances* (Curtois и Qu, 2014) и два начални графика: добър (10 384 точки) и слаб (60 621 точки).

## Инсталиране

Нужен е Python 3.11.

```bash
conda create -n neads_nurses_v2 python=3.11 -y
conda activate neads_nurses_v2
pip install -r requirements.txt
```

## Стартиране

```bash
# Автоматични проверки (няколко секунди)
python -m pytest tests

# Кратка проба (около 2 минути)
python main_experiments.py --config configs/quick_test.yaml

# Основен експеримент, таблица 21.2.8-2 (около 5 часа)
python main_experiments.py
```

Прекъснат експеримент продължава, когато същата команда се пусне отново. Резултатите се записват в папка `results/`.

Други експерименти от дисертацията:

| Таблица | Команда | Най-дълго време |
|---|---|---:|
| 21.2.5-2, първи ред | `python main_experiments.py --config configs/table_21_16.yaml` | 40 минути |
| 21.2.5-2, втори и трети ред | `python main_experiments.py --config configs/table_21_16_exploratory.yaml` | 4 часа |
| 21.2.6-1 | `python main_experiments.py --config configs/table_21_17.yaml` | 50 часа |
| 21.2.7-3 (NEADS без PSO) | `python main_neads_controller.py` | 72 часа |
| 21.2.8-1 | `python main_experiments.py --config configs/table_21_22.yaml` | 32 часа |

## Структура

| Папка | Съдържание |
|---|---|
| `configs/` | Настройки на експериментите |
| `data/` | Входни данни и начални графици |
| `nurse_rostering/` | Описание на задачата и оценка на графика |
| `structure_aware/`, `milp_optimization/` | Действия за подобряване и методи за избор |
| `custom_neat/`, `neads_controller/` | NEADS и връзката му с избора на действие |
| `experiment_utils/` | Изпълнение на експериментите и запис на резултатите |
| `original_results/` | Резултати, използвани в дисертацията |
| `reproduced_results/`, `reference/` | Повторна проверка и стойности за съпоставка |
| `tests/` | Автоматични проверки |

Имената на файловете и папките запазват по-ранната номерация на таблиците, например `table_21_16` съответства на таблица 21.2.5-2 в дисертацията. Останалите съответствия са в `original_results/README.md`.

## Резултати

Независима проверка на равновероятния избор (таблица 21.2.8-2, по пет изпълнения):

| Начален график | Начално наказание | Средно крайно наказание | Намаление |
|---|---:|---:|---:|
| Добър | 10 384 | 8 567,8 | 17,5% |
| Слаб | 60 621 | 9 957,8 | 83,6% |

Експериментите са ограничени по време, затова при повторно пускане резултатите може да се различават.

## Свързани хранилища

- [Планиране на софтуерен екип – версия 1](https://github.com/mitk0one/ga-software-team-planning)
- [Планиране на софтуерен екип – версия 2](https://github.com/mitk0one/ga-software-team-planning-v2)
- [Преместване на товари в склад](https://github.com/mitk0one/neads-warehouse-relocation)
- [Графици за персонал – версия 1](https://github.com/mitk0one/neads-staff-scheduling-v1)

## Лиценз и цитиране

Кодът е под лиценз MIT (`LICENSE`). NEADS е изграден върху [neat-python](https://github.com/CodeReclaimers/neat-python) (BSD 3-Clause, вж. `THIRD_PARTY_NOTICES.md`).

Lyubchev, D. (2026) *NEADS – staff scheduling, version 2* [Software]. GitHub. Available at: https://github.com/mitk0one/neads-staff-scheduling-v2

## Литература

Curtois, T. and Qu, R. (2014) *Computational results on new staff scheduling benchmark instances*. Technical report. ASAP Research Group, School of Computer Science, University of Nottingham.
