.venv/bin/python diagnose_prose_fit.py \
  --checkpoint checkpoints/all-in-one2.pt \
  --records curriculum_qa/prose_reading_3.jsonl --count 20 \
  --output /tmp/fit.json
