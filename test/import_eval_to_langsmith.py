"""在 langsmith上建立评估数据集
从 evaluation_case.json 中读取所有用例，转化为langsmith examples 上传云端
"""

import json
import sys
from pathlib import Path
import os

#os.environ["LANGSMITH_API_KEY"] = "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"
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "IT_client"

proj_dir = Path(__file__).resolve().parent.parent
case_path = proj_dir / "test/evaluation_case.json"
sys.path.append(str(proj_dir))

from langsmith import Client

from users import get_current_user


# 读取本地评估数据集
with open(case_path, "rt", encoding="utf-8") as f:
    cases = json.load(f)

# 创建云端数据集
client = Client()
dataset_name = "Client_agent_evaluation"

try:
    client.delete_dataset(dataset_name=dataset_name)
    print(f"删除旧数据集{dataset_name}")
except:
    pass

eval_user = get_current_user()
dataset = client.create_dataset(dataset_name=dataset_name, description="IT 智能客服评估数据集")

for case in cases:
    input = {
        "question": case["input"],
        "context": {
            "user_id": eval_user["user_id"],
            "user_email": eval_user["user_email"]
        }
    }

    output = {
        "expected_tool_calls_sequence": case["expected_tool_calls_sequence"],
        "expected_final_answer_contains": case["expected_final_answer_contains"],
        "expected_final_answer_not_contains": case["expected_final_answer_not_contains"]
    }

    client.create_example(dataset_id=dataset.id,
                          inputs=input,
                          outputs=output,
                          metadata={"case_id": case["id"]})
    
print(f"已导入数据集 {dataset_name}")
print(f"数据集ID: {dataset.id}")
print(f"共导入数据: {len(cases)} 条")