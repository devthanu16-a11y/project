import logging
from typing import Dict, Any, List, Optional
from ..models.schemas import RiskAssessmentRequest, RiskAssessmentResponse
from .weather_service import weather_service
from .historical_service import historical_service
from .rag_service import rag_service

logger = logging.getLogger(__name__)

class RiskAssessmentService:
    """
    Multimodal Plant Disease Risk Assessment Service adhering to the IEEE Research Specification.
    Fuses:
      1. Image-based disease evidence score (I_s) from CNN inference
      2. Historical geographical evidence score (H_s) from spatial proximity
      3. Weather environmental suitability score (W_s) from disease-specific microclimate models
    Formula:
      R = alpha * I_s + beta * H_s + gamma * W_s
    where alpha + beta + gamma = 1.0.
    """
    DEFAULT_ALPHA = 0.50  # Image evidence weight
    DEFAULT_BETA = 0.20   # Historical geographical evidence weight
    DEFAULT_GAMMA = 0.30  # Weather suitability weight

    def calculate_multimodal_risk(
        self,
        disease_name: str,
        visual_confidence: float,
        weather_suitability: Dict[str, Any],
        historical_records: List[Dict[str, Any]],
        radius_km: float = 50.0,
        alpha: float = DEFAULT_ALPHA,
        beta: float = DEFAULT_BETA,
        gamma: float = DEFAULT_GAMMA
    ) -> Dict[str, Any]:
        """
        Calculates multimodal risk score R = alpha * I_s + beta * H_s + gamma * W_s.
        Handles missing historical or meteorological evidence with explicit reporting.
        """
        # Validate weights sum to 1.0
        total_w = alpha + beta + gamma
        if abs(total_w - 1.0) > 0.001:
            alpha = alpha / total_w
            beta = beta / total_w
            gamma = gamma / total_w

        # 1. Compute I_s (Image Evidence Score, 0-100)
        if "healthy" in disease_name.lower():
            # For healthy crop, disease presence evidence is inverted
            I_s = max(0.0, (1.0 - visual_confidence) * 100.0)
        else:
            I_s = visual_confidence * 100.0

        # 2. Compute H_s (Historical Geographical Evidence Score, 0-100)
        has_historical_evidence = len(historical_records) > 0
        H_s = 0.0
        contributing_outbreaks = []

        if has_historical_evidence:
            severity_weights = {"severe": 1.0, "high": 0.85, "moderate": 0.60, "low": 0.35}
            accumulated_h = 0.0

            for rec in historical_records:
                dist = rec.get("distance_km", 50.0)
                # Distance attenuation: closer outbreaks exert higher risk pressure
                proximity_factor = max(0.05, 1.0 - (dist / radius_km))
                sev = str(rec.get("severity_level", "moderate")).lower()
                sev_factor = severity_weights.get(sev, 0.60)
                
                # Disease match bonus: if historical disease equals detected disease
                match_mult = 1.25 if rec.get("disease_name", "").lower() == disease_name.lower() else 0.75

                score_term = proximity_factor * sev_factor * match_mult * 40.0
                accumulated_h += score_term
                contributing_outbreaks.append({
                    "id": rec.get("id"),
                    "disease": rec.get("disease_name"),
                    "distance_km": dist,
                    "proximity_factor": round(proximity_factor, 3),
                    "weighted_contribution": round(score_term, 2)
                })

            H_s = min(100.0, round(accumulated_h, 1))

        # 3. Compute W_s (Weather Suitability Score, 0-100)
        suitability_ratio = weather_suitability.get("suitability_score", 0.30)
        W_s = round(suitability_ratio * 100.0, 1)

        # 4. Multimodal Fusion Calculation
        # If historical evidence is unavailable, dynamically re-normalize weights to avoid penalizing lack of data
        if not has_historical_evidence:
            norm_factor = alpha + gamma
            effective_alpha = round(alpha / norm_factor, 3)
            effective_beta = 0.0
            effective_gamma = round(gamma / norm_factor, 3)
            R = effective_alpha * I_s + effective_gamma * W_s
        else:
            effective_alpha = alpha
            effective_beta = beta
            effective_gamma = gamma
            R = effective_alpha * I_s + effective_beta * H_s + effective_gamma * W_s

        R = min(100.0, max(0.0, round(R, 1)))

        # 5. Risk Categorization
        if R < 30.0:
            category = "Low"
        elif R < 60.0:
            category = "Moderate"
        elif R < 80.0:
            category = "High"
        else:
            category = "Severe"

        return {
            "risk_score": R,
            "risk_level": category,
            "formula_definition": "R = alpha * I_s + beta * H_s + gamma * W_s",
            "weights_configured": {
                "alpha_image": alpha,
                "beta_history": beta,
                "gamma_weather": gamma
            },
            "weights_effective": {
                "alpha_effective": effective_alpha,
                "beta_effective": effective_beta,
                "gamma_effective": effective_gamma
            },
            "component_scores": {
                "image_evidence_score_Is": round(I_s, 1),
                "historical_evidence_score_Hs": round(H_s, 1),
                "weather_suitability_score_Ws": round(W_s, 1)
            },
            "evidence_availability": {
                "image_vision_available": True,
                "historical_records_available": has_historical_evidence,
                "historical_records_count": len(historical_records),
                "weather_data_available": True
            },
            "contributing_historical_outbreaks": contributing_outbreaks,
            "disclaimer": (
                "Empirical multimodal risk assessment index calculated from foliar computer vision, "
                "spatial epidemiological proximity, and meteorological modeling. "
                "Not a calibrated statistical probability."
            )
        }

    async def compute_risk(self, request: RiskAssessmentRequest) -> RiskAssessmentResponse:
        """
        Full risk evaluation endpoint workflow.
        """
        lat = request.coordinates.latitude
        lon = request.coordinates.longitude

        # 1. Weather & suitability
        weather = await weather_service.get_current_weather(lat, lon)
        disease_name = request.visual_prediction.predicted_class if request.visual_prediction else "Healthy"
        confidence = request.visual_prediction.confidence if request.visual_prediction else 0.5
        weather_suitability = weather_service.assess_disease_suitability(disease_name, weather)

        # 2. Historical proximity
        outbreaks = await historical_service.get_nearby_outbreaks(lat, lon, radius_km=50.0, crop=request.crop_type)

        # 3. Calculate multimodal risk
        risk_calc = self.calculate_multimodal_risk(
            disease_name=disease_name,
            visual_confidence=confidence,
            weather_suitability=weather_suitability,
            historical_records=outbreaks
        )

        # 4. Standard agronomic guidance
        preventative = [
            "Maintain optimal field aeration and avoid high-density transplanting.",
            "Balance nitrogen fertilizer usage with potassium (K2O) supplementation.",
            "Monitor water drainage channels during persistent rains and overcast weather."
        ]
        curative = [
            "Isolate identified diseased foliage clusters to limit sporulation and splash spread.",
            "Apply approved targeted antifungal or antibacterial treatments (e.g., Tricyclazole for Blast, Copper Hydroxide for BLB).",
            "Conduct routine surveillance within a 1 km perimeter of the identified locus."
        ]

        # 5. RAG synthesis
        rag_explanation = await rag_service.generate_disease_explanation(
            disease_name=disease_name,
            confidence=confidence,
            weather=weather,
            historical_cases=len(outbreaks),
            nearby_records=outbreaks
        )

        return RiskAssessmentResponse(
            risk_level=risk_calc["risk_level"],
            risk_score=risk_calc["risk_score"],
            primary_threat=disease_name,
            location_source=request.location_source or "user_manual",
            formula=risk_calc.get("formula_definition"),
            weights_configured=risk_calc.get("weights_configured"),
            weights_effective=risk_calc.get("weights_effective"),
            component_scores=risk_calc.get("component_scores"),
            evidence_availability=risk_calc.get("evidence_availability"),
            contributing_historical_outbreaks=risk_calc.get("contributing_historical_outbreaks"),
            multimodal_factors={
                "weather": weather,
                "weather_suitability": weather_suitability,
                "nearby_historical_outbreaks_count": len(outbreaks),
                "historical_records": outbreaks,
                "risk_breakdown": risk_calc
            },
            preventative_guidance=preventative,
            curative_measures=curative,
            rag_explanation=rag_explanation,
            disclaimer=risk_calc.get("disclaimer")
        )

risk_service = RiskAssessmentService()
