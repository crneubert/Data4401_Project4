# Data4401_Project4

[Feature-only classifier notebook](Feature_Only_Classifier.ipynb) includes the executed feature-only results.

**Pending rerun:** Current results still exclude 28 Alex images with missing annotations. Once those features are completed in the workbook, rerun the entire notebook to regenerate the model and results using all 485 images. The current run uses 457 annotated images and a 69-image test set.

## Final CNN and Phase 2 handoff

- [Final_CNN.ipynb](Final_CNN.ipynb): exact five-crop inference used for the HoldoutSet01 model column.
- [Final_CNN_Training.ipynb](Final_CNN_Training.ipynb): baseline training and last-block fine-tuning recipe.
- [Train/validation predictions and probabilities](final_cnn_handoff/cnn_train_validation_predictions.csv): 339 training + 72 validation rows for feature analysis.
- [HoldoutSet01 model predictions](final_cnn_handoff/cnn_holdout01_predictions.csv): these match the model column in the Excel file.
- [Phase2_CNN_Feature_Comparison.ipynb](Phase2_CNN_Feature_Comparison.ipynb): feature-only, original frozen-CNN-plus20, and feature/prediction correlation code ready to rerun on the completed workbook labels. New Phase2 cells are source only, not a completed-label rerun.

The final image-only model is fine-tuned ResNet-18 with five-crop mean probabilities (61/69 on the common development test subset). It is distinct from the calibrated single-output model in `Alex_Kelly_Classifier.ipynb`, which is preserved. The old frozen-CNN-plus20 comparison recorded 57/69 (82.6%); no 82.4% result is recorded in this handoff. Scores on 69 versus 74 images are not directly interchangeable.

Exact inference requires `notebook_outputs/best_finetuned_model.pt`; its SHA256 is in `final_cnn_handoff/model_provenance.json`. That checkpoint is shared separately and is not included in this source upload. Use `final_cnn.py` rather than the older model file to reproduce the Excel predictions. Model training/validation outputs are not independent final evaluation; use validation rows for exploratory Phase2 correlations and keep the holdout answers out of tuning.
