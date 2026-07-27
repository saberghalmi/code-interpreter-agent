\# 🤖 Data Insight Agent — Code Interpreter Agent



Un agent IA qui permet d'interroger n'importe quel fichier CSV en langage naturel. L'IA écrit et exécute du code Python en temps réel pour donner des réponses basées sur les vraies données — pas des réponses inventées.



\## 🎯 Fonctionnalités



\- 📂 \*\*Upload de n'importe quel CSV\*\* — notes scolaires, ventes, sport, santé, finance, etc.

\- 💬 \*\*Questions en langage naturel\*\* — pose ta question comme tu la formulerais à un humain

\- 🐍 \*\*Génération et exécution de code Python en direct\*\* — l'agent écrit du code pandas, l'exécute, et donne le résultat réel

\- 📊 \*\*Statistiques automatiques\*\* — aperçu instantané du dataset (lignes, colonnes, valeurs manquantes)

\- 🕓 \*\*Historique des questions/réponses\*\* dans la même session

\- 🎨 \*\*Interface web moderne\*\* construite avec Streamlit



\## 🛠️ Stack technique



\- \*\*Python\*\* — langage principal

\- \*\*LangChain\*\* (`langchain-experimental`) — orchestration de l'agent IA

\- \*\*Google Gemini API\*\* — modèle de langage (gratuit)

\- \*\*Pandas\*\* — manipulation des données CSV

\- \*\*Streamlit\*\* — interface web interactive



\## 🧠 Comment ça marche



1\. L'utilisateur upload un fichier CSV

2\. L'utilisateur pose une question en français ou en anglais

3\. L'agent LangChain analyse la structure des données

4\. L'agent \*\*génère du code Python\*\* (ex: `df.groupby('produit')\['montant'].sum()`)

5\. Ce code est \*\*réellement exécuté\*\* dans un environnement sandbox

6\. Le résultat calculé est renvoyé et reformulé en réponse humaine



Cette approche (Code Interpreter / Agent + outil d'exécution) est la même utilisée par des outils comme ChatGPT Advanced Data Analysis — elle garantit que les réponses sont basées sur de vrais calculs, pas sur des approximations du modèle de langage.



\## 🚀 Installation et lancement



```bash

\# Cloner le repo

git clone https://github.com/saberghalmi/nom-du-repo.git

cd nom-du-repo



\# Créer un environnement virtuel

python -m venv venv

venv\\Scripts\\activate      # Windows

source venv/bin/activate   # macOS/Linux



\# Installer les dépendances

pip install -r requirements.txt



\# Configurer la clé API (obtenir une clé gratuite sur aistudio.google.com)

\# Créer un fichier .env avec :

\# GOOGLE\_API\_KEY=ta\_cle\_ici



\# Lancer l'application

streamlit run app.py

```



\## 🔒 Sécurité



\- Exécution de code encadrée via `create\_pandas\_dataframe\_agent` avec gestion des erreurs

\- Clé API jamais exposée dans le code (chargée via `.env`, exclu du dépôt Git)

\- Données traitées localement en session, non stockées de façon persistante



\## 📌 Limites connues



\- Le niveau gratuit de l'API Gemini impose un quota de requêtes par jour

\- L'exécution de code généré par IA comporte des risques inhérents ; ce projet est à visée pédagogique/démonstrative



\## 👤 Auteur



\*\*Saber Ghalmi\*\*

Étudiant en Génie Informatique Industrielle — ENET'COM Sfax

Portfolio : \[saberghalmi.github.io](https://saberghalmi.github.io)

GitHub : \[@saberghalmi](https://github.com/saberghalmi)



\## 📄 Licence



Ce projet est disponible en open source à des fins éducatives.



