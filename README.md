# Data4401 Project 4

Team Carrboro classified photos by Alex Dekhtyar and Kelly Bodwin for [Project 4](DATA4401-Project04.pdf).

## Phase 1 and Holdout Set 1

- [Calibrated ResNet-18](Alex_Kelly_Classifier.ipynb) scored 63/74 (85.1%) on the development test split. The [mid-project summary](output/pdf/Carrboro_Model_Summary.pdf) describes that model.
- [Five-crop ResNet-18](Final_CNN.ipynb) scored 61/69 (88.4%) on the previously evaluated development subset. Its [training recipe](Final_CNN_Training.ipynb) and [saved Holdout Set 1 predictions](final_cnn_handoff/cnn_holdout01_predictions.csv) reproduce the model column in the [working workbook](Project04-TestSet01-ModelPredictions-TeamPending.xlsx). The [team's Holdout Set 1 PDF](output/pdf/Carrboro_Holdout_Set_1.pdf) includes intentional manual adjustments.
- [DINOv3 ViT-S/16](DINOv3_Classifier.ipynb) is Carrboro's best-performing classifier on the saved development evaluations. Its logistic regression probe scored 67/74 (90.5%) on the review PNGs. The calibrated ResNet-18 scored 63/74 (85.1%) on those same PNGs.

## Phase 2

The team confirmed human review of all 20 binary annotations on 485 photos (256 Alex and 229 Kelly). The [Alex workbook](outputs/alex_manual_review/Alex_review.xlsx) and [Kelly workbook](outputs/kelly_manual_review/Kelly_review.xlsx) have no missing feature values. Composition features include close-up framing, downward and upward views, background blur, foreground framing, and leading lines. Content features include people, animals, food or drink, tabletop games, and live performances.

The [feature-only notebook](Feature_Only_Classifier.ipynb) uses 339 training, 72 validation, and 74 test photos. The annotations alone predict 53/74 (71.6%) correctly, compared with 39/74 (52.7%) for the majority baseline.

The [Phase 2 notebook](Phase2_CNN_Feature_Comparison.ipynb) compares frozen ResNet-18 embeddings with and without the 20 annotations. Both models scored 62/74 (83.8%) on the same review PNGs. Adding the annotations reduced test log loss from 0.379 to 0.374. The [model comparison CSV](outputs/phase2_results/model_comparison.csv) records the full results.

On the 72 validation photos, dominant architecture had the strongest association toward Alex (r = -0.762 with predicted Kelly probability), and having a person as the main subject had the strongest association toward Kelly (r = +0.554). See the [feature correlations](outputs/phase2_results/final_cnn_feature_correlations_validation.csv) and [five-crop CNN predictions](final_cnn_handoff/cnn_train_validation_predictions.csv).

## Holdout Set 2

The course Dropbox folder contains 46 PNGs named `TestSet03-Image01.png` through `TestSet03-Image46.png` in `HoldoutSet02/`. The assignment PDF lists 24. The [DINOv3 predictions](outputs/dinov3/holdout02_predictions.csv) cover the entire folder so the team can match predictions by filename to the class submission. The classwide ensemble has a single shared submission.

The [fitted linear probe](outputs/dinov3/linear_probe.joblib) stores Carrboro's classifier head and the exact backbone revision. The [DINOv3 notebook](DINOv3_Classifier.ipynb) downloads the pretrained backbone from Hugging Face, fits the head on the training split, and includes a Holdout Set 2 export cell.

The five-crop ResNet-18 also has a separate Holdout Set 2 exporter. It requires `torch`, `torchvision`, `Pillow`, and `numpy`, along with the separately shared checkpoint at `notebook_outputs/best_finetuned_model.pt`. Its SHA-256 is in [model provenance](final_cnn_handoff/model_provenance.json).

```powershell
python final_cnn.py --holdout2 HoldoutSet02
```

The ResNet-18 command saves filenames, predictions, and both class probabilities to `final_cnn_handoff/cnn_holdout02_predictions.csv`.
