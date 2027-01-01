![splat-digest · 3D Gaussian Splatting](.github/assets/splat-digest.webp)

<p align="center">
  <a href="#запуск-на-github"><strong>Запуск&nbsp;на&nbsp;GitHub</strong></a> &emsp;
  <a href="#локальный-запуск">Локальный&nbsp;запуск</a> &emsp;
  <a href="#источники">Источники</a> &emsp;
  <a href="#настройки">Настройки</a>
</p>

# 3DGS для дронов и интерьеров

**splat-digest** каждый день присылает в Telegram статьи, релизы, новости и обсуждения
о 3D Gaussian Splatting. Бот ставит каждому материалу от 0 до 10 баллов и по-русски объясняет,
чем он полезен для аэросъёмки или реконструкции интерьеров.

Статья с arXiv, её код на GitHub и обсуждения на других площадках могут попасть в одну карточку.

> **6/10** *(по аннотации 9)* 🟩🟩🟩⬜⬜<br>
> **AeroGS: Gaussian Splatting for Large-Scale UAV Scenes**
>
> Авторы восстанавливают большие сцены по снимкам с дрона.<br>
> 🔎 *По полному тексту* · Модель обучают по блокам. Метод проверили на Mill-19.
>
> 🚁 дроны · 💻 код · `#aerial`<br>
> источник | код ★77 | HF ▲42 | HN ▲120

<sub>Сокращённый пример на <a href="tests/test_pipeline.py">тестовых данных</a>.</sub>

В этом примере DeepSeek дал статье 9 баллов по аннотации и снизил оценку до 6 после чтения
полного текста. Статья осталась в подборке. По умолчанию для карточки достаточно **5/10**.
В конце выпуска бот отдельно показывает до 25 ссылок на материалы ниже порога.

## Запуск на GitHub

**[Пошаговая инструкция без установки Python →](SETUP.md)**

1. Если у вас ещё нет своей копии проекта, нажмите **Fork** и включите автоматические запуски на вкладке **Actions**.
2. Создайте бота через [@BotFather](https://t.me/BotFather) и отправьте новому боту `/start`.
3. В своём форке откройте **Settings → Secrets and variables → Actions** и добавьте три секрета.

   | Секрет | Значение |
   | --- | --- |
   | `TELEGRAM_BOT_TOKEN` | Токен от BotFather |
   | `TELEGRAM_CHAT_ID` | ID чата с ботом |
   | `LLM_API_KEY` | Ключ [DeepSeek](https://platform.deepseek.com/) |

   Для **Kimi** сначала задайте `LLM_PROVIDER=kimi` на вкладке **Variables**,
   затем сохраните ключ Moonshot в `LLM_API_KEY`.

4. В **Actions → daily-digest → Run workflow** выполните `check-sources` → `seed` → `run`.
   Запускайте команды по одной, дожидаясь завершения каждой.

> [!TIP]
> Команда `seed` нужна один раз, чтобы пропустить старые публикации. Сразу после неё
> первый выпуск может оказаться пустым.

<details>
<summary><strong>Когда приходит выпуск</strong></summary>

В [GitHub Actions](.github/workflows/digest.yml) основной запуск запланирован на **07:23 МСК**
(04:23 UTC). GitHub иногда задерживает или пропускает запуски, поэтому в расписании есть ещё
две попытки в 09:53 и 15:17 МСК. Бот пропустит плановый запуск, если с последней отправки
прошло меньше 12 часов. Для ручного запуска интервал `min_hours_between` по умолчанию равен `0`.

</details>

## Локальный запуск

Нужен **Python 3.11+**. Команды ниже подходят для macOS и Linux.

```bash
git clone https://github.com/Auqaa/splat-digest.git
cd splat-digest
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

1. В `.env` укажите ключ DeepSeek в `LLM_API_KEY` и токен бота в `TELEGRAM_BOT_TOKEN`.
   Удалите комментарий после ключа, иначе бот примет его за часть ключа.
2. Отправьте боту `/start`, выполните `splat-digest chat-id` и впишите номер в `TELEGRAM_CHAT_ID`.
3. Проверьте источники, отметьте старые записи как прочитанные и посмотрите выпуск в терминале.

```bash
splat-digest check-sources
splat-digest seed
splat-digest dry-run
```

`check-sources` и `seed` работают без ключа модели. Используйте `seed` только при первом запуске.
`dry-run` обращается к платному API модели. Для отправки в Telegram выполните отдельную команду.

```bash
splat-digest run
```

## Источники

| Раздел выпуска | Откуда приходят материалы |
| --- | --- |
| 📄 **Статьи** | arXiv, Hugging Face Daily Papers, Semantic Scholar, OpenReview и список MrNeRF |
| 🛠 **Инструменты и код** | Релизы и новые репозитории GitHub, модели и Spaces на Hugging Face |
| 🏭 **Индустрия и продукты** | RadianceFields, DJI Enterprise, Pix4D, Skydio, XGRIDS, Matterport, Polycam, Niantic Spatial |
| 💬 **Сообщество** | Hacker News, Reddit и Bluesky |

Чтобы оставить только статьи с arXiv и релизы инструментов, задайте
`SOURCES=arxiv_rss,arxiv,github_releases`. Списки репозиториев, сайтов и поисковые запросы
можно менять в [sources.toml](sources.toml).

<details>
<summary><strong>Все 13 источников, фильтры и ключи доступа</strong></summary>

| Имя в `SOURCES` | Что проверяет бот |
| --- | --- |
| `arxiv_rss` | Ежедневные объявления в cs.CV, cs.GR и cs.RO. Бот берёт новые статьи и публикации из смежных категорий, пропускает обновления версий. |
| `arxiv` | Поиск по API arXiv за 7 дней на случай пропусков в RSS. |
| `hf_daily` | Статьи из Hugging Face Daily Papers и голоса читателей. |
| `s2` | Публикации за 21 день, площадки и цитирования из Semantic Scholar. Без `S2_API_KEY` сервис часто отвечает кодом 429. |
| `openreview` | Работы на OpenReview за 14 дней. |
| `awesome` | Новые статьи и ссылки на код из [подборки MrNeRF](https://github.com/MrNeRF/awesome-3D-gaussian-splatting). |
| `github_releases` | Релизы за неделю из Atom-лент gsplat, COLMAP, OpenSplat, ODM, Brush, SuperSplat, LichtFeld Studio, Spark и плагина для Unity. |
| `github_repos` | Репозитории за последние 14 дней с 15 звёздами и более. В Actions GitHub сам подставляет `GITHUB_TOKEN`. |
| `hf_hub` | До 20 новых моделей и Spaces на Hugging Face. |
| `vendors` | RSS или новые ссылки на сайтах компаний. |
| `hn` | Обсуждения на Hacker News через Algolia. |
| `reddit` | RSS сообществ r/GaussianSplatting, r/photogrammetry и r/UAVmapping. В GitHub Actions возможна ошибка 403. |
| `bluesky` | Посты в Bluesky с пятью лайками и более. |

Для **Bluesky** задайте `BLUESKY_HANDLE` и пароль приложения `BLUESKY_APP_PASSWORD`.
Без них бот пропустит этот источник.

При первом запуске бот запоминает текущие ссылки из списка `awesome` и с сайтов в режиме `links`.
Затем на сайтах он ищет новые адреса по шаблону `link_pattern` и читает `og:title` и `og:description`.
Если `check-sources` показывает «ПУСТО», проверьте шаблон. Для страниц, где ссылки появляются
только после выполнения JavaScript, используйте RSS.

</details>

## Настройки

Локально задайте параметры в `.env` по [образцу](.env.example). В GitHub Actions откройте
**Settings → Secrets and variables → Actions → Variables**.

| Переменная | Как настроить |
| --- | --- |
| `MIN_RELEVANCE` | Задайте порог для карточек. По умолчанию он равен `5`. |
| `SOURCES` | Перечислите источники через запятую. По умолчанию выбраны все 13. Для Bluesky нужна авторизация. |
| `LLM_PROVIDER` | Оставьте `deepseek` или выберите `kimi`. |
| `LLM_MODEL` | По умолчанию бот использует `deepseek-flash` для DeepSeek и `kimi-k2.6` для Kimi. |
| `LLM_BASE_URL` | Оставьте пустым, чтобы использовать стандартный адрес API провайдера. |
| `DEEP_READ` | Для DeepSeek чтение полных текстов включено. Чтобы отключить его, задайте `0`. |

<details>
<summary><strong>Как бот оценивает статьи и почему оценка может измениться</strong></summary>

Больше всего баллов получают работы про аэросъёмку и интерьеры. Для релизов, новостей
и обсуждений действуют отдельные критерии.

В аннотации авторы могут опустить ограничения метода. Поэтому из статей arXiv с оценкой **7/10**
и выше бот выбирает до пяти лучших для повторного разбора.
DeepSeek (`deepseek-flash`) читает HTML или PDF через `deepseek_read_url` и разбирает метод,
данные, результаты, требования к оборудованию и ограничения. Если оценка изменилась,
в карточке видны обе. Без подтверждения загрузки бот сохраняет только разбор аннотации.
У длинных статей последние разделы могут не попасть в контекст модели.

Для **Kimi** задайте `LLM_PROVIDER=kimi` и сохраните ключ Moonshot в `LLM_API_KEY`.
В этом режиме бот оценивает статьи только по аннотациям.

</details>

<details>
<summary><strong>Запрос к модели и формат ответа</strong></summary>

При запуске бот сверяет модель с ответом `GET /models`. Для DeepSeek он отключает режим
Thinking и запрашивает первичную оценку в JSON. Если API вернёт ошибку генерации в теле
ответа с HTTP 200, бот повторит запрос.

В [splat_digest/llm.py](splat_digest/llm.py) находятся критерии для каждого типа записи
(`SYSTEM_PROMPT`), инструкция для чтения статьи (`DEEP_PROMPT`) и поля первичного ответа.

| Группа | Поля JSON |
| --- | --- |
| Оценка и объяснение | `relevance`, `relevance_reason`, `practical_value` |
| Содержание | `summary_ru`, `key_contribution`, `tags` |
| Признаки | `drone_relevant`, `indoor_relevant`, `code_available`, `is_paper` |

</details>

<details>
<summary><strong>Расходы на API и лимиты</strong></summary>

При 50–150 новых записях в день ориентир для DeepSeek Flash составляет **$1–3 в месяц**
за первичную оценку и ещё около **$1** за чтение статей. Итог зависит от длины текстов,
времени запуска и [тарифов DeepSeek](https://api-docs.deepseek.com/quick_start/pricing/).
В журнале запуска строка `LLM usage` показывает расход токенов.

Локально можно ограничить число новых записей за запуск (`MAX_ITEMS_LLM=150`), повысить порог
для чтения полного текста (`DEEP_READ_MIN=7`) или уменьшить число таких статей (`DEEP_READ_MAX=5`).
В скобках указаны значения по умолчанию.

</details>

<details>
<summary><strong>Повторы, сбои и хранение данных</strong></summary>

- Бот объединяет записи по идентификатору arXiv, затем сравнивает заголовки без учёта регистра и пунктуации.
- Если источник вернул ошибку, в начале выпуска появится предупреждение. Если все источники завершились с ошибкой, бот пропустит отправку.
- Бот помечает материалы как отправленные и обновляет списки ссылок только после того, как Telegram примет все сообщения.
- При повторном запуске бот использует готовые оценки. Если модель пропустила запись, бот попробует снова, когда источник вернёт её в следующий раз.
- Историю отправок и ответы модели бот хранит в SQLite (`data/state.db`). В GitHub Actions база сохраняется в кеше между запусками.

</details>

## Тесты

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

[Тесты](tests/test_pipeline.py) имитируют ответы источников, модели и Telegram. Ключи API для них не нужны.
