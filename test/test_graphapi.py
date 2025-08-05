import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from graphapi import *
import json

graph = connect()

symptom_types = get_symptom_types(graph)
# print(json.dumps(symptom_types, indent=2, ensure_ascii=False))

print('count: ', count_symptoms_by_type(graph, symptom_types["基础问诊"][0]["id"]))
symptoms_0 = get_symptoms_by_type(graph, symptom_types["基础问诊"][0]["id"])
print(json.dumps(symptoms_0, ensure_ascii=False, indent=2))

prescription_scores = get_prescription_scores_by_symptoms(graph, [s["id"] for s in symptoms_0])
for p in prescription_scores:
    p['prescription'].pop("embedding", None)
# print(json.dumps(prescription_scores, indent=2, ensure_ascii=False))