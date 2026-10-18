## Что сделано
<!-- Кратко: что добавлено/изменено -->

## Связанная задача
Closes #<номер issue>

## Тип изменения
- [ ] feat
- [ ] fix
- [ ] docs
- [ ] chore
- [ ] refactor
- [ ] test

## Чек-лист
- [ ] `uv run pre-commit run --all-files` проходит
- [ ] Числа в отчёте совпадают с `eda_stats.csv`
- [ ] `hash_manifest.json` обновлён (если менялись данные)
- [ ] Воспроизводимость проверена повторным прогоном

## Как проверить
```bash
uv run python scripts/eda.py
uv run python scripts/verify_manifest.py
