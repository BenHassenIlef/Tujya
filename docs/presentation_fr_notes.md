# Tujya · Validation du projet : texte de l'orateur

Une partie par diapositive, dans l'ordre. Environ 45 à 60 secondes chacune, soit 13 à 15 minutes en tout.

## 1. Couverture

Bonjour à tous. Nous sommes Melek Bouabid, Mohamed Raed Bouhali et Ilef Ben Hassen, et nous allons vous présenter Tujya. Tujya est une plateforme d'aide à la décision pour les fabricants de médicaments et de compléments alimentaires. Après une courte découverte du projet, nous allons nous concentrer sur son assistant : le RAG qui retrouve les documents, l'agent LangGraph et ses étapes, puis la manière dont nous l'avons évalué.

## 2. Le problème

Avant de mettre un nouveau médicament ou un complément en production, un laboratoire doit répondre à trois questions. D'abord, ses principes actifs interagissent-ils avec d'autres médicaments ? Ensuite, la molécule présente-t-elle un risque toxique ? Et enfin, le comprimé ressemble-t-il à un produit déjà sur le marché, au risque qu'un patient les confonde ? Le problème, c'est que ces informations sont éparpillées : bases d'interactions, notices officielles, articles scientifiques, catalogues d'images de comprimés. Les équipes R&D et qualité perdent du temps à tout croiser à la main.

## 3. Notre solution

Notre solution, c'est Tujya : une seule application qui réunit ces vérifications. On peut scanner une photo de comprimé : l'application la compare à 380 comprimés existants et propose les cinq plus proches, avec leur niveau de confiance, comme vous le voyez sur la capture. On peut aussi photographier une boîte : l'OCR lit la marque et les principes actifs. Ensuite, on vérifie les interactions et la toxicité. Et enfin, un assistant répond aux questions en citant les notices et les articles. Précisons que c'est une aide aux premières vérifications, pas une validation réglementaire.

## 4. Architecture

Voici l'architecture, en deux temps. Hors ligne, nous préparons tout : les données sont nettoyées et traitées avec PySpark ; les modèles sont entraînés sur Kaggle avec une recherche d'hyperparamètres Optuna ; ils sont ensuite exportés en ONNX ; et les documents sont indexés dans Qdrant avec le modèle d'embedding bge-m3. Ensuite, à chaque requête, l'interface React appelle l'API FastAPI, qui interroge les modèles ONNX pour la vision et Ollama pour le langage, ainsi que PostgreSQL et Qdrant pour les données.

## 5. RAG

Passons au module AI Engineering. L'assistant s'appuie sur un RAG. Le corpus réunit 171 notices openFDA, près de 4 900 résumés PubMed et 8 611 paires d'interactions. Nous le découpons en passages de 1 500 caractères maximum, et nous ne stockons jamais les sections de posologie. Les passages sont transformés en vecteurs avec bge-m3, un modèle multilingue, et stockés dans Qdrant. Nous avons testé plusieurs configurations sur 85 questions en français et en anglais. La meilleure est la recherche hybride, mots-clés plus vecteurs, avec une réécriture de la question en anglais : MRR de 0,839. Nous avions fixé la règle avant de voir les résultats : le meilleur score sous deux secondes par question. Un reranker atteint 0,922, mais il prend onze secondes : nous ne l'avons donc pas mis en service.

## 6. Agent et sécurité

Au-dessus du RAG, nous avons un agent LangGraph qui dispose de six outils : identifier un comprimé, vérifier une interaction, chercher dans les documents, prédire la toxicité, entre autres. Les mêmes outils sont aussi exposés par un serveur MCP. Le modèle qui rédige est qwen2.5 en trois milliards de paramètres, servi localement par Ollama. Un petit modèle ne suit pas toujours ses instructions, alors la sécurité est dans le code, pas seulement dans le prompt. Une question de dose est refusée avant même d'appeler le LLM, comme sur la capture. Ensuite, chaque phrase de la réponse est contrôlée. Sur nos 96 questions de test : zéro phrase de posologie, zéro phrase affirmant qu'une association est sans danger, et 100 % des réponses se terminent par l'avertissement.

## 7. Graphe LangGraph

Voici l'intérieur de l'agent : un graphe LangGraph à cinq nœuds, qui partagent un même état. Premier nœud, understand : il ne fait pas appel au LLM. Il détecte la langue, retrouve les principes actifs cités, traduit les marques comme Doliprane en principes actifs et ajoute les comprimés que l'utilisateur a confirmés. Il repère aussi les questions de dose. C'est la seule arête conditionnelle du graphe : si c'est une question de dose, on saute directement au nœud safety, qui refuse, sans jamais appeler le LLM. Sinon, deuxième nœud, tools : le LLM choisit les outils à appeler, six au maximum. Comme un petit modèle oublie parfois un outil, des règles complètent : avec deux médicaments, on vérifie toujours l'interaction, et on cherche toujours dans les documents. Troisième nœud, retrieve : il rassemble les résultats et numérote les sources. Quatrième, answer : qwen2.5 rédige la réponse en citant ces numéros, et elle est diffusée phrase par phrase. Enfin, safety : il retire les phrases qui ne sont pas appuyées par une source, ajoute les citations manquantes, et termine toujours par l'avertissement.

## 8. Une réponse citée

Voici une vraie réponse de l'application. L'utilisateur demande, en français, si le fluconazole et le citalopram interagissent. L'agent appelle d'abord l'outil de vérification des interactions, qui trouve dans DDInter une interaction de gravité « Major ». Il ajoute ensuite les passages des notices openFDA. La réponse est rédigée en français, et chaque affirmation porte un numéro qui renvoie à une source réelle, listée sous la réponse. Le pharmacien ou l'ingénieur qualité peut donc vérifier chaque phrase. C'est exactement ce que nous voulions : ne pas faire confiance au modèle, mais pouvoir contrôler ce qu'il dit.

## 9. Évaluation

Comment avons-nous évalué le système ? Tout part d'un jeu de 96 questions vérifiées à la main : 49 en français, 47 en anglais, de neuf types, par exemple interactions, contre-indications, effets indésirables ou marques. Pour 85 d'entre elles, nous savons quels passages du corpus contiennent la réponse : ce sont les qrels. Première étape, la recherche : pour chaque configuration, nous calculons Hit@5, nDCG et MRR. La recherche hybride avec réécriture est la meilleure : elle trouve un bon passage dans les cinq premiers pour 91 % des questions. Deuxième étape, la génération : RAGAS mesure la fidélité, la précision du contexte et la pertinence, avec phi4-mini comme juge. Nous ajoutons nos propres règles de sécurité. Troisième étape, et c'est important : nous avons vérifié le juge lui-même. Sur 30 réponses annotées à la main, le juge dit « fidèle » 22 fois, nous seulement 16 fois. L'accord est de 0,31 en kappa. Nous lisons donc les scores RAGAS comme un plafond, pas comme une vérité. Tous les scripts et les résultats sont dans le dossier src/evaluation.

## 10. Résultats de génération

Comment savoir si les réponses sont bonnes ? Nous les avons évaluées avec RAGAS sur 96 questions, avec un juge d'une autre famille de modèles, phi4-mini, pour éviter qu'un modèle se juge lui-même. La fidélité est de 0,93 : presque toutes les affirmations sont appuyées par les passages. La précision du contexte est de 0,94, et 95 % des phrases citées sont confirmées par leur source. La pertinence, 0,70, est plus basse, et le temps médian de réponse est de 4,9 secondes. Nous voulons être honnêtes sur une limite : en comparant le juge à nos propres annotations sur 30 réponses, l'accord n'est que de 0,31 en kappa. Le juge est souvent trop indulgent, donc ces scores sont probablement optimistes.

## 11. Conclusion

Pour conclure : Tujya réunit dans un seul outil les premières vérifications d'un médicament, et chaque résultat est accompagné de sa source. Trois chiffres à retenir : la recherche trouve un bon passage dans les cinq premiers résultats pour 90,6 % des questions ; l'assistant a une fidélité de 0,93 ; et il n'a donné aucune posologie sur nos 96 questions. Nous sommes aussi conscients des limites. Notre jeu de questions est petit, 96 questions seulement. Le juge automatique est trop indulgent. Les notices du corpus sont en anglais, donc les questions en français dépendent de la réécriture. Et Tujya reste une aide à la décision, pas une validation réglementaire. Les suites naturelles seraient d'élargir le jeu de test, de le faire valider par des pharmaciens, et d'ajouter des notices en français.

## 12. Merci

Merci pour votre attention. Nous sommes prêts à répondre à vos questions, et nous pouvons aussi vous faire une démonstration en direct de l'application si vous le souhaitez.
