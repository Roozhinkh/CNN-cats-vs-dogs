CNN - Cats vs Dogs 

0. Introduktion
Målet är att bygga och träna en Convolutional Neural Network (CNN) för bildklassificering.
Vi har valt Cats vs Dogs-datasetet (bilder av katter och hundar).Datasetet består av två klasser (cat, dog) och används för att träna en modell som kan skilja mellan dessa.

1. Datapreparering
- Bilderna låg från början i mapparna cats_set/ och dogs_set/.
- Flyttades in i projektets mappstruktur: data/catsdogs/.
- Omformning: alla bilder skalades om till 128×128 pixlar.
- Normalisering: pixelvärden omvandlades till [0,1] och standardiserades.
- Data augmentation användes (RandomResizedCrop, RandomHorizontalFlip) för att minska överanpassning.

2. CNN-modell
- Flera konvolutionslager (Conv2D) + BatchNorm + ReLU.
- Pooling (MaxPooling2D) reducerade dimensioner och gjorde modellen mer robust.
- Dropout användes för att motverka överanpassning.
- Fully Connected Layer i slutet för klassificering i 2 klasser.
- Totalt antal parametrar: ca 300k.

3. Träning
- Optimerare: AdamW
- Förlustfunktion: CrossEntropyLoss
- Antal epoker: 10 (med early stopping, modellen stannade efter 7 epoker).
- Batch size: 64
- Enheten var MPS (Metal Performance Shaders) på MacBook M2.

4. Resultat
- Test accuracy ≈ 56 % (bättre än slump 50 %, men förbättringspotential).
- Classification report:
    * cats_set: precision ≈ 0.54, recall ≈ 0.78
    * dogs_set: precision ≈ 0.60, recall ≈ 0.34
- Confusion matrix visade att modellen var bättre på att känna igen katter än hundar.
- Sparade artefakter i outputs/:
    * loss_curve.png – tränings- och valideringsförlust
    * acc_curve.png – tränings- och valideringsnoggrannhet
    * confusion_matrix.png + .csv
    * classification_report.txt
    * best_model.pt

5. Slutsats
- CNN-modellen lärde sig känna igen mönster i datasetet men fastnade kring 56 % noggrannhet.
- Prestandan kan förbättras med:
    * Mer data augmentation (rotation, brightness, zoom).
    * Djupare nätverk eller transfer learning (ex. ResNet18).
    * Finjustering av hyperparametrar (learning rate, batch size).
- Trots begränsad noggrannhet visar uppgiften hur CNN kan användas praktiskt för bildklassificering.

6. Körning
- Installera beroenden:
    pip install -r requirements.txt

- Träna modellen:
    python train.py --dataset imagefolder --data-dir ./data/catsdogs --epochs 10 --batch-size 64 --img-size 128 --augment

