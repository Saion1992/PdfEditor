import json
import sys

from dotenv import load_dotenv

load_dotenv()

from editor import apply_edit_plan
from models import EditPlan

# usage: python run.py input.pdf plan.json output.pdf
src, plan_file, out = sys.argv[1:4]
with open(plan_file) as f:
    plan = EditPlan.model_validate(json.load(f))
with open(src, "rb") as f:
    result, reports = apply_edit_plan(f.read(), plan)
with open(out, "wb") as f:
    f.write(result)
print(json.dumps(reports, indent=2))
sys.exit(any(r["status"] != "success" for r in reports))
