# «Ma'lumotlar bazasi va Data mining»

Darslikdagi SQL va Python misollari umumiy namunaviy o'quv bazasi
([`namuna-baza.db`](../namuna-baza.db)) ustida bajariladi. Bazani yuklab olish
tartibi va jadvallar ro'yxati [bosh sahifada](../README.md) berilgan.

## Qaysi dastur bilan ishlash mumkin

| Bosqich | Dastur | Izoh |
|---|---|---|
| SQL mavzulari (SELECT, JOIN, indeks, tranzaksiya) | **DB Browser for SQLite** | Grafik oyna, o'rnatish oson |
| Data mining mavzulari (Python misollari) | **Python 3** | `sqlite3` moduli Python tarkibida tayyor holda keladi |
| Muqobil (ixtiyoriy) | VS Code va SQLite kengaytmasi | SQL va Python bitta muhitda |

Pythondan ulanish namunasi:

```python
import sqlite3

baza = sqlite3.connect("namuna-baza.db")
for qator in baza.execute("SELECT soz, turkum FROM lemma LIMIT 5"):
    print(qator)
```

## Eslatmalar

- Yuklab olingan fayl shaxsiy nusxa bo'lgani uchun INSERT, UPDATE va DELETE
  buyruqlarini unda erkin sinash mumkin. Baza buzilsa, u qaytadan yuklab olinadi.
- O'zgartirish mashqlari (6, 8 va 9-mavzular) ham shu nusxada bajariladi.
