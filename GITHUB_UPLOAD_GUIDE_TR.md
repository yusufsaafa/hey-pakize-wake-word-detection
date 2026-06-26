# GitHub'a Yükleme Rehberi

## 1. GitHub'da boş repository oluştur

Önerilen repository adı:

```text
hey-pakize-wake-word-detection
```

Public seç. README, `.gitignore` veya license ekleme; projede zaten bulunuyorlar.

## 2. Terminalde proje klasörüne gir

```bash
cd ~/Desktop/hey-pakize-wake-word-detection
```

## 3. Git deposunu oluştur ve commit al

```bash
git init
git branch -M main
git add .
git commit -m "feat: publish Hey Pakize wake word detection project"
```

## 4. GitHub repository'sini bağla

```bash
git remote add origin https://github.com/yusufsaafa/hey-pakize-wake-word-detection.git
git push -u origin main
```

## 5. Kontrol

```bash
git status
```

Beklenen sonuç:

```text
On branch main
Your branch is up to date with 'origin/main'.
nothing to commit, working tree clean
```
