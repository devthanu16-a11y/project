import json
import logging
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from langchain_core.prompts import PromptTemplate

from ..core.config import settings
from .firebase_service import firebase_service
from .historical_service import historical_service
from .knowledge_base import get_disease_knowledge, resolve_canonical_disease_name
from .rag_service import rag_service
from .weather_service import weather_service

logger = logging.getLogger(__name__)


ADVISORY_PROMPT_TEMPLATE = PromptTemplate.from_template(
    """You are an expert rice plant pathologist and agricultural extension advisor.
The trained CNN computer-vision model has ALREADY classified the leaf image/video.
You MUST NOT change or re-classify the predicted disease. Use ONLY the verified context below.

CNN PREDICTION:
- Predicted Disease: {predicted_disease}
- Confidence: {confidence_pct:.1f}% (Uncertain threshold check: {is_uncertain})
- Model: {model_name} ({model_version})

FARMER CROP CONTEXT:
- Crop Stage: {crop_stage}
- Soil Test Information: {soil_test_info}
- Current Fertilizer Details: {fertilizer_history}

WEATHER & SUITABILITY:
{weather_context}

CONFIRMED HISTORICAL REPORTS NEARBY:
{historical_context}

VERIFIED AGRICULTURAL KNOWLEDGE BASE & QDRANT RAG CHUNKS:
{kb_context}

STRICT RULES:
1. Ground every explanation strictly in the verified agricultural facts above.
2. Never invent fertilizer quantities, chemical dosages, or fake outbreak reports.
3. Never claim weather or fertilizer caused the disease unless confirmed by data; separate confirmed facts from possible contributing factors and unknown factors.
4. If diagnosis is uncertain (confidence below threshold), emphasize taking another clear, close-up, well-lit leaf photograph before taking chemical action.
5. Output ONLY valid JSON (no markdown fences) with these exact keys:
{{
  "predicted_disease": "{predicted_disease}",
  "confidence": {confidence_float},
  "farmer_summary": "2-3 sentence simple farmer-friendly summary explaining the diagnosis and next steps",
  "symptoms": ["..."],
  "possible_causes": ["..."],
  "prevention_methods": ["..."],
  "nutrient_recommendations": ["..."],
  "treatment_options": ["..."],
  "monitoring_advice": ["..."],
  "limitations": ["..."]
}}"""
)


class AdvisoryService:
    """
    AI-Powered Rice Disease Diagnosis and Farmer Advisory Engine.
    Combines trained CNN outputs, verified 6-class agricultural KB, Qdrant + LangChain RAG,
    Open-Meteo weather/forecast suitability, confirmed historical reports, and Google Gemini.
    """

    @staticmethod
    def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            match = re.search(r"\{[\s\S]*\}", cleaned)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                    return parsed if isinstance(parsed, dict) else None
                except Exception:
                    return None
        return None

    async def generate_advisory(
        self,
        predicted_disease: str,
        confidence: float,
        class_probabilities: Dict[str, float],
        model_name: str = "MobileNetV3-Large",
        model_version: str = "v2.0-PyTorch-TransferLearning",
        media_reference: str = "uploaded_media",
        media_type: str = "image",
        prediction_timestamp: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        district: Optional[str] = None,
        state: Optional[str] = None,
        location_name: Optional[str] = None,
        report_date: Optional[str] = None,
        crop_stage: Optional[str] = None,
        soil_test_info: Optional[str] = None,
        fertilizer_history: Optional[str] = None,
        frame_predictions: Optional[List[Dict[str, Any]]] = None,
        weather_override: Optional[Dict[str, Any]] = None,
        historical_override: Optional[List[Dict[str, Any]]] = None,
        persist: bool = True,
    ) -> Dict[str, Any]:
        if not predicted_disease or not str(predicted_disease).strip():
            raise ValueError("CNN disease prediction is required before generating an advisory.")

        canonical_disease = resolve_canonical_disease_name(predicted_disease)
        kb = get_disease_knowledge(canonical_disease)
        threshold = float(settings.CNN_CONFIDENCE_THRESHOLD)
        conf_val = max(0.0, min(1.0, float(confidence)))
        is_uncertain = conf_val < threshold
        pred_ts = prediction_timestamp or (datetime.utcnow().isoformat() + "Z")

        # 1. Weather & Disease Suitability
        has_coords = latitude is not None and longitude is not None
        if weather_override is not None:
            weather_data = dict(weather_override)
        elif has_coords:
            weather_data = await weather_service.get_weather_for_observation(
                float(latitude), float(longitude), capture_datetime=report_date
            )
        else:
            weather_data = {}

        if has_coords and weather_data:
            suitability = weather_service.assess_disease_suitability(canonical_disease, weather_data)
            weather_analysis = {
                "available": True,
                "latitude": float(latitude),
                "longitude": float(longitude),
                "current_weather": {
                    "temperature_celsius": weather_data.get("temperature_celsius"),
                    "relative_humidity_percent": weather_data.get("relative_humidity_percent"),
                    "precipitation_mm": weather_data.get("precipitation_mm"),
                    "wind_speed_kmh": weather_data.get("wind_speed_kmh"),
                    "observation_time": weather_data.get("observation_time"),
                    "source": weather_data.get("source"),
                },
                "forecast": weather_data.get("forecast", []),
                "forecast_available": bool(weather_data.get("forecast_available", False)),
                "disease_suitability": suitability.get("suitability_score"),
                "suitability_level": suitability.get("suitability_level"),
                "risk_category": suitability.get("risk_category"),
                "risk_factors": suitability.get("risk_factors", []),
                "explanation": suitability.get("explanation", ""),
                "disclaimer": suitability.get(
                    "disclaimer",
                    "Weather suitability indicates environmental favorability only and does not prove that a disease is present.",
                ),
            }
        else:
            weather_analysis = {
                "available": False,
                "current_weather": None,
                "forecast": [],
                "forecast_available": False,
                "disease_suitability": None,
                "suitability_level": "Not Evaluated (Location Required)",
                "risk_category": "Unavailable without coordinates",
                "risk_factors": [],
                "explanation": "Provide GPS or manual field coordinates to retrieve current weather, 3-day forecast, and environmental disease suitability.",
                "disclaimer": "Weather values are never fabricated when coordinates are absent.",
            }

        # 2. Historical Disease Retrieval (Qdrant + Firestore + Verified ICAR Records)
        if historical_override is not None:
            historical_records = list(historical_override)
        elif has_coords:
            historical_records = await historical_service.get_nearby_outbreaks(
                lat=float(latitude),
                lon=float(longitude),
                radius_km=100.0,
                crop="Rice",
                district=district,
                state=state,
                disease_name=canonical_disease,
                report_date=report_date,
            )
        else:
            historical_records = []

        # 3. Knowledge Base + Qdrant RAG Chunks
        rag_chunks = rag_service.retrieve_relevant_knowledge(canonical_disease, limit=4)

        # 4. Build "Why Did This Disease Occur?" (Causal Analysis)
        confirmed_info: List[str] = [
            f"CNN vision classification ({model_name}): {canonical_disease} at {conf_val * 100:.1f}% confidence.",
        ]
        if is_uncertain:
            confirmed_info.append(
                f"Confidence ({conf_val * 100:.1f}%) is below the {threshold * 100:.0f}% certainty threshold; diagnosis is provisional."
            )
        if weather_analysis["available"]:
            cw = weather_analysis["current_weather"]
            confirmed_info.append(
                f"Observed weather ({cw.get('source')}): {cw.get('temperature_celsius')}°C, {cw.get('relative_humidity_percent')}% RH, {cw.get('precipitation_mm')} mm precipitation."
            )
        if historical_records:
            confirmed_info.append(
                f"{len(historical_records)} confirmed historical outbreak report(s) retrieved near the selected region (nearest: {historical_records[0].get('location')} at {historical_records[0].get('distance_km')} km)."
            )
        elif has_coords:
            confirmed_info.append("Zero confirmed historical disease reports found in the surrounding database for these coordinates.")

        possible_factors: List[str] = list(kb.get("common_causes", [])) if kb else [
            "Reliable knowledge base entry for this label is unavailable."
        ]
        if weather_analysis["available"] and (weather_analysis.get("disease_suitability") or 0) >= 0.5:
            possible_factors.append(
                f"Current weather suitability is '{weather_analysis.get('risk_category')}' — ambient conditions may support pathogen survival/spread, though weather alone does not prove cause."
            )

        cannot_determine: List[str] = []
        if not crop_stage:
            cannot_determine.append("Exact crop growth stage (not provided by user).")
        if not soil_test_info:
            cannot_determine.append("Soil NPK status, pH, and micronutrient levels (requires a soil test).")
        if not fertilizer_history:
            cannot_determine.append("Recent nitrogen/potassium fertilizer timing and dosage history.")
        if not has_coords:
            cannot_determine.append("Site-specific microclimate and historical regional outbreak proximity (no coordinates provided).")
        cannot_determine.append("Cultivar genetic resistance and seed treatment history cannot be determined from a leaf photograph alone.")

        # 5. Nutrient & Fertilizer Advisory (No invented quantities from a photo)
        if kb:
            ng = kb["nutrient_guidance"]
            missing_inputs = []
            if not crop_stage:
                missing_inputs.append("crop growth stage")
            if not soil_test_info:
                missing_inputs.append("soil test results (NPK/pH)")
            if not fertilizer_history:
                missing_inputs.append("recent fertilizer application details")

            nutrient_recs_list = [
                ng["nitrogen_attention"],
                ng["potassium_considerations"],
                ng["other_nutrients"],
                ng["balanced_npk_importance"],
                ng["organic_manure_soil_health"],
                ng["soil_test_reason"],
            ]
            if missing_inputs:
                nutrient_recs_list.append(
                    f"To provide rate-specific guidance, please share your {', '.join(missing_inputs)}, or follow your local Soil Health Card / KVK recommendation."
                )
            nutrient_advisory = {
                "nitrogen_management": ng["nitrogen_attention"],
                "potassium_management": ng["potassium_considerations"],
                "other_nutrients": ng["other_nutrients"],
                "balanced_npk_importance": ng["balanced_npk_importance"],
                "organic_manure_soil_health": ng["organic_manure_soil_health"],
                "soil_test_recommended": ng["soil_test_recommended"],
                "soil_test_reason": ng["soil_test_reason"],
                "missing_context_requested": missing_inputs,
                "photo_prescription_warning": "Exact fertilizer quantities are NOT prescribed from a leaf photograph alone. Follow regional Soil Health Card or KVK rates.",
            }
        else:
            nutrient_recs_list = ["Soil testing and consultation with your local KVK are recommended before adjusting fertilizers."]
            nutrient_advisory = {
                "nitrogen_management": "Reliable disease-specific nitrogen guidance unavailable.",
                "potassium_management": "Consult local extension officer.",
                "other_nutrients": "Conduct a soil test.",
                "balanced_npk_importance": "Maintain balanced NPK per Soil Health Card.",
                "organic_manure_soil_health": "Maintain soil organic matter.",
                "soil_test_recommended": True,
                "soil_test_reason": "Soil test required.",
                "missing_context_requested": ["crop growth stage", "soil test results", "fertilizer history"],
                "photo_prescription_warning": "Exact fertilizer quantities are not prescribed from a leaf photograph.",
            }

        # 6. Structured Prevention & Treatment Plan (A-G)
        if kb:
            to = kb["treatment_options"]
            management_plan = {
                "immediate_actions": to.get("immediate_actions", []),
                "field_management": to.get("field_management", []),
                "water_management": to.get("water_management", []),
                "nutrient_management": to.get("nutrient_management", []),
                "biological_control": to.get("biological_control", []),
                "chemical_treatment": to.get("chemical_control", []),
                "future_prevention": to.get("future_prevention", []),
                "kvk_guidance": "If symptoms worsen or reliable local product guidance is unavailable, consult your nearest Krishi Vigyan Kendra (KVK) or state agricultural extension officer before applying chemical or antibiotic sprays.",
            }
            flat_treatments: List[str] = []
            for key in ["immediate_actions", "field_management", "water_management", "biological_control"]:
                flat_treatments.extend(to.get(key, []))
            for chem in to.get("chemical_control", []):
                flat_treatments.append(
                    f"{chem.get('product_info')} ({chem.get('official_source')}): {chem.get('label_instructions')}"
                )
        else:
            management_plan = {
                "immediate_actions": ["Reliable treatment details unavailable; consult local agricultural extension officer / KVK."],
                "field_management": [],
                "water_management": [],
                "nutrient_management": [],
                "biological_control": [],
                "chemical_treatment": [],
                "future_prevention": [],
                "kvk_guidance": "Consult local KVK or state agricultural extension officer.",
            }
            flat_treatments = ["Consult local KVK or agricultural extension officer."]

        # 7. Sources & Citations
        sources: List[Dict[str, str]] = []
        if kb:
            for ref in kb.get("references", []):
                sources.append({
                    "title": ref.get("title", ""),
                    "institution": ref.get("institution", ""),
                    "publication_date": ref.get("publication_date", ""),
                    "url": ref.get("url", ""),
                    "type": "Official Disease Reference",
                })
        for hr in historical_records[:5]:
            if hr.get("source_url") or hr.get("source_document"):
                sources.append({
                    "title": hr.get("source_document", "Historical Outbreak Bulletin"),
                    "institution": hr.get("source_institution", "ICAR / State Dept"),
                    "publication_date": hr.get("reported_date", ""),
                    "url": hr.get("source_url", ""),
                    "type": "Confirmed Historical Outbreak",
                })

        # 8. LangChain + Gemini RAG Synthesis (Explanation Generator Only)
        weather_text = json.dumps(weather_analysis, default=str)
        hist_text = json.dumps(historical_records[:4], default=str) if historical_records else "None found within radius."
        kb_text = "\n\n".join(
            f"[{c.get('topic', 'Reference')}] {c.get('content', '')} (Source: {c.get('citation', '')})"
            for c in rag_chunks
        ) or (kb.get("overview", "") if kb else "No knowledge base entries found.")

        rendered_prompt = ADVISORY_PROMPT_TEMPLATE.format(
            predicted_disease=canonical_disease,
            confidence_pct=conf_val * 100.0,
            confidence_float=round(conf_val, 4),
            is_uncertain=str(is_uncertain),
            model_name=model_name,
            model_version=model_version,
            crop_stage=crop_stage or "Not provided",
            soil_test_info=soil_test_info or "Not provided",
            fertilizer_history=fertilizer_history or "Not provided",
            weather_context=weather_text,
            historical_context=hist_text,
            kb_context=kb_text,
        )

        gemini_raw = await rag_service.invoke_gemini_text(rendered_prompt, timeout_sec=8.0)
        gemini_json = self._extract_json_block(gemini_raw) if gemini_raw else None
        generation_engine = "Google Gemini + Qdrant/LangChain RAG" if gemini_json else "Verified ICAR/IRRI/TNAU Knowledge RAG Engine"

        # Strict grounding: fallback cleanly to KB lists if Gemini omitted or offline
        symptoms = (gemini_json.get("symptoms") if gemini_json and isinstance(gemini_json.get("symptoms"), list) and gemini_json.get("symptoms") else None) or (kb.get("symptoms", []) if kb else ["Reliable symptom description unavailable."])
        possible_causes = (gemini_json.get("possible_causes") if gemini_json and isinstance(gemini_json.get("possible_causes"), list) and gemini_json.get("possible_causes") else None) or possible_factors
        prevention_methods = (gemini_json.get("prevention_methods") if gemini_json and isinstance(gemini_json.get("prevention_methods"), list) and gemini_json.get("prevention_methods") else None) or (kb.get("prevention_methods", []) if kb else [])
        monitoring_advice = (gemini_json.get("monitoring_advice") if gemini_json and isinstance(gemini_json.get("monitoring_advice"), list) and gemini_json.get("monitoring_advice") else None) or (kb.get("monitoring_advice", []) if kb else [])

        limitations: List[str] = list(cannot_determine)
        if is_uncertain:
            limitations.insert(
                0,
                f"Uncertain CNN prediction ({conf_val * 100:.1f}% < {threshold * 100:.0f}% threshold). Upload a sharper, close-up, well-lit image of the affected leaf before applying any chemical treatment.",
            )
        if kb is None:
            limitations.append("Knowledge base does not contain sufficient verified data for this disease label.")

        farmer_summary = (
            (gemini_json.get("farmer_summary") if gemini_json and isinstance(gemini_json.get("farmer_summary"), str) else None)
            or (
                f"Uncertain diagnosis ({canonical_disease} at {conf_val * 100:.1f}% confidence, below the {threshold * 100:.0f}% threshold). Please upload another clear, close-up leaf image for reliable verification."
                if is_uncertain
                else (kb.get("overview") if kb else f"CNN detected {canonical_disease} ({conf_val * 100:.1f}% confidence).")
            )
        )

        advisory_id = str(uuid.uuid4())
        result: Dict[str, Any] = {
            "advisory_id": advisory_id,
            "created_at": datetime.utcnow().isoformat() + "Z",
            "generation_engine": generation_engine,
            # Requirement 1: CNN Prediction Integration
            "predicted_disease": canonical_disease,
            "raw_predicted_class": predicted_disease,
            "confidence": round(conf_val, 4),
            "confidence_threshold": threshold,
            "is_uncertain": is_uncertain,
            "diagnosis_status": "uncertain" if is_uncertain else "confident",
            "uncertain_message": (
                f"Prediction confidence ({conf_val * 100:.1f}%) is below {threshold * 100:.0f}%. Please upload another clear, well-lit, close-up photograph of the leaf before deciding on treatment."
                if is_uncertain
                else None
            ),
            "class_probabilities": class_probabilities,
            "model_name": model_name,
            "model_version": model_version,
            "media_reference": media_reference,
            "media_type": media_type,
            "prediction_timestamp": pred_ts,
            "location_name": location_name or (f"{district}, {state}" if district or state else "Observation Field"),
            # Requirement 8 structured keys
            "symptoms": symptoms,
            "possible_causes": possible_causes,
            "weather_analysis": weather_analysis,
            "historical_reports": historical_records,
            "prevention_methods": prevention_methods,
            "nutrient_recommendations": nutrient_recs_list,
            "treatment_options": flat_treatments,
            "monitoring_advice": monitoring_advice,
            "limitations": limitations,
            "sources": sources,
            # Detailed structured blocks for the 10 Frontend Dashboard Cards
            "disease_overview": {
                "disease_name": canonical_disease,
                "causal_pathogen": kb.get("causal_pathogen", "Unknown") if kb else "Unknown",
                "disease_type": kb.get("disease_type", "Foliar Classification") if kb else "Unknown",
                "crop_stages_affected": kb.get("crop_stages_affected", []) if kb else [],
                "farmer_summary": farmer_summary,
                "warning_signs": kb.get("warning_signs", []) if kb else [],
            },
            "causal_analysis": {
                "confirmed_information": confirmed_info,
                "possible_contributing_factors": possible_factors,
                "cannot_be_determined": cannot_determine,
            },
            "nutrient_advisory": nutrient_advisory,
            "management_plan": management_plan,
            "cultural_management": kb.get("cultural_management", []) if kb else [],
            "biological_management": kb.get("biological_management", []) if kb else [],
            "frame_predictions": frame_predictions,
            "rag_chunks_used": len(rag_chunks),
        }

        if persist:
            storage_res = firebase_service.save_advisory_record({
                "advisory_id": advisory_id,
                "created_at": result["created_at"],
                "predicted_disease": canonical_disease,
                "confidence": round(conf_val, 4),
                "is_uncertain": is_uncertain,
                "model_name": model_name,
                "media_type": media_type,
                "media_reference": media_reference,
                "location_name": result["location_name"],
                "latitude": latitude,
                "longitude": longitude,
                "generation_engine": generation_engine,
                "historical_reports_count": len(historical_records),
                "weather_suitability": weather_analysis.get("risk_category"),
            })
            result["storage_status"] = storage_res.get("status", "saved")

        return result


advisory_service = AdvisoryService()
