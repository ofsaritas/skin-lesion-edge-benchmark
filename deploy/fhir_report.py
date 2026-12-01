"""FHIR R4B output for one AI triage result: Bundle(Device, Observation, DiagnosticReport).

Diagnoses use a local code system for the seven ISIC 2018 Task 3 classes; mapping
to SNOMED CT must be done with a terminology service before clinical use.
"""
import datetime as dt
import uuid

from fhir.resources.R4B.bundle import Bundle

CODE_SYSTEM = "urn:vl-derm:codesystem:isic2018-task3-dx"
DISPLAY = {"MEL": "Melanoma", "NV": "Melanocytic nevus", "BCC": "Basal cell carcinoma",
           "AKIEC": "Actinic keratosis / intraepithelial carcinoma", "BKL": "Benign keratosis-like lesion",
           "DF": "Dermatofibroma", "VASC": "Vascular lesion"}


def build_bundle(probs, classes, model_label, model_version, decided_by, referred, patient_id, image_id,
                 melanoma_flag, uncertainty):
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    dev_id, obs_id, rep_id = (str(uuid.uuid4()) for _ in range(3))
    top = max(range(len(classes)), key=lambda i: probs[i])
    device = {
        "resourceType": "Device", "id": dev_id,
        "deviceName": [{"name": model_label, "type": "model-name"}],
        "version": [{"value": model_version}],
        "note": [{"text": f"Inference tier: {decided_by}"}],
    }
    observation = {
        "resourceType": "Observation", "id": obs_id, "status": "preliminary",
        "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "imaging"}]}],
        "code": {"text": "AI classification of dermoscopic skin lesion image"},
        "subject": {"reference": f"Patient/{patient_id}"},
        "effectiveDateTime": now,
        "device": {"reference": f"urn:uuid:{dev_id}"},
        "derivedFrom": [{"reference": f"Media/{image_id}"}],
        "valueCodeableConcept": {"coding": [{"system": CODE_SYSTEM, "code": classes[top], "display": DISPLAY[classes[top]]}]},
        "interpretation": [{"text": "Melanoma suspected - expedite dermatology review" if melanoma_flag else "No melanoma flag"}],
        "component": [
            *({"code": {"coding": [{"system": CODE_SYSTEM, "code": c, "display": DISPLAY[c]}]},
               "valueQuantity": {"value": round(float(p), 4), "unit": "probability", "system": "http://unitsofmeasure.org", "code": "1"}}
              for c, p in zip(classes, probs)),
            {"code": {"text": "Predictive uncertainty (1 - max softmax)"},
             "valueQuantity": {"value": round(float(uncertainty), 4), "unit": "1", "system": "http://unitsofmeasure.org", "code": "1"}},
            {"code": {"text": "Referred from edge to cloud model"}, "valueBoolean": bool(referred)},
        ],
        "note": [{"text": "AI-generated, decision support only; requires clinician confirmation."}],
    }
    report = {
        "resourceType": "DiagnosticReport", "id": rep_id, "status": "preliminary",
        "code": {"text": "AI dermoscopy triage report"},
        "subject": {"reference": f"Patient/{patient_id}"},
        "effectiveDateTime": now, "issued": now,
        "result": [{"reference": f"urn:uuid:{obs_id}"}],
        "conclusion": f"{DISPLAY[classes[top]]} (p={probs[top]:.2f}); decided by {decided_by} model"
                      + ("; melanoma flag raised" if melanoma_flag else ""),
    }
    bundle = {
        "resourceType": "Bundle", "type": "collection", "timestamp": now,
        "entry": [{"fullUrl": f"urn:uuid:{r['id']}", "resource": r} for r in (device, observation, report)],
    }
    return Bundle.model_validate(bundle).model_dump_json(exclude_none=True)
