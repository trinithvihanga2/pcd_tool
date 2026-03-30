# Basic (uses defaults: 33 views, 5 trials, seed 42)
python run_pipeline.py --data_source_directory normalize_models/

# With custom parameters
python run_pipeline.py --data_source_directory normalized_object/ \
                       --output ./results \
                       --n_views 33 \
                       --trials 10 \
                       --seed 123