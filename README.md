# Six-month mentorship projects

The original notebooks, datasets and recorded outputs are unchanged. Run the companion with Python 3.12 or 3.14 from the repository root using `python -m pip install -r requirements.txt` then `streamlit run app.py`. Community Cloud uses main and app.py. No API credentials are required.

Choose a project from the sidebar. Direct links use `?project=student-performance` or another key from PROJECTS in app.py. Reset clears the controls for the selected project. Use de-identified examples only.

## Scope and reproducibility

- Student scores, store orders, home sales and heart records use the original CSVs. Names and customer IDs are excluded from the store dashboard. NYC trips default to synthetic data because nyc_taxi_trip.csv is missing. Trip uploads stay in memory.
- No trained model exports are stored here. The interactive models refit on first use, then cache in memory. The heart demo preserves the original pre-split scaling and fixes the random split to 42 for repeatability. This can leak validation information. For learning only.
- The HR demo reproduces the random forest baseline with the stratified split. The later optional hr_dataset_ml.csv pipeline cannot run without that file. Insurance uses the degree-two Lasso model. Segmentation uses the five-component Gaussian mixture with the ratio feature. The bank chart is descriptive.
- The rice and sentiment metrics come from saved outputs in notebook 10. The climate model comparison and image accuracy come from notebook 11. These two views explore results without pretending to generate new neural predictions.
- Never use this project for diagnosis, pricing or hiring decisions.

