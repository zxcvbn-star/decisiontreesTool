# Instrukcja uruchomienia projektu

## 1. Utworzenie środowiska wirtualnego

Otwórz terminal w PyCharm i wykonaj polecenie:

```powershell
python -m venv .venv
```

## 2. Aktywacja środowiska

W terminalu wykonaj:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 3. Instalacja wymaganych bibliotek

Wykonaj polecenie:

```powershell
pip install -r requirements.txt
```

## 4. Uruchomienie serwera

Wykonaj polecenie:

```powershell
python manage.py runserver
```

## 5. Otwarcie aplikacji

Otwórz przeglądarkę internetową i przejdź pod adres:

http://127.0.0.1:8000/

Aby zatrzymać serwer, wróć do terminala i naciśnij `Ctrl + C`.
