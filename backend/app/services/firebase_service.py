import logging
import os
import uuid
from datetime import datetime
from typing import Optional, Any, Dict, List
from ..core.config import settings

logger = logging.getLogger(__name__)

class FirebaseService:
    """
    Firebase integration service for Authentication & Firestore record persistence.
    Saves and queries multimodal plant disease analysis records.
    """
    COLLECTION_NAME = "plant_disease_analyses"
    ADVISORY_COLLECTION = "rice_disease_advisories"

    def __init__(self):
        self.app = None
        self.db = None
        self.is_initialized = False
        self._local_records_store: List[Dict[str, Any]] = []
        self._local_advisories_store: List[Dict[str, Any]] = []
        self._initialize()

    def _initialize(self):
        try:
            import firebase_admin
            from firebase_admin import credentials, firestore

            cred_path = settings.FIREBASE_CREDENTIALS_PATH
            if cred_path and os.path.exists(cred_path):
                cred = credentials.Certificate(cred_path)
                if not firebase_admin._apps:
                    self.app = firebase_admin.initialize_app(cred, {
                        'projectId': settings.FIREBASE_PROJECT_ID
                    })
                else:
                    self.app = firebase_admin.get_app()
                self.db = firestore.client()
                self.is_initialized = True
                logger.info("Firebase Admin initialized with credentials file.")
            elif settings.FIREBASE_PROJECT_ID:
                self.is_initialized = True
                logger.info(f"Firebase configured with project ID: {settings.FIREBASE_PROJECT_ID}")
        except Exception as e:
            logger.warning(f"Firebase Admin initialization deferred: {e}")
            self.app = None
            self.db = None
            self.is_initialized = False

    def get_db(self) -> Optional[Any]:
        return self.db

    def save_analysis_record(self, record_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Persists a completed multimodal plant disease analysis record into Firestore.
        Falls back to persistent local storage when admin service credentials are not attached.
        """
        record_id = record_data.get("id") or str(uuid.uuid4())
        record_data["id"] = record_id
        if "timestamp" not in record_data:
            record_data["timestamp"] = datetime.utcnow().isoformat()

        if self.db:
            try:
                doc_ref = self.db.collection(self.COLLECTION_NAME).document(record_id)
                doc_ref.set(record_data)
                logger.info(f"Analysis record successfully stored in Firestore: {record_id}")
                return {"id": record_id, "status": "stored_in_firestore"}
            except Exception as e:
                logger.error(f"Failed to save record to Firestore: {e}")

        # Store in local memory / fallback store
        self._local_records_store.append(record_data)
        logger.info(f"Analysis record stored in local fallback store: {record_id}")
        return {"id": record_id, "status": "stored_locally"}

    def get_recent_analyses(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Fetches recent plant analysis records.
        """
        if self.db:
            try:
                docs = (
                    self.db.collection(self.COLLECTION_NAME)
                    .order_by("timestamp", direction="DESCENDING")
                    .limit(limit)
                    .stream()
                )
                return [doc.to_dict() for doc in docs]
            except Exception as e:
                logger.warning(f"Could not retrieve records from Firestore: {e}")

        return list(reversed(self._local_records_store))[:limit]

    def save_advisory_record(self, advisory_data: Dict[str, Any]) -> Dict[str, Any]:
        """Persists generated AI disease diagnosis & farmer advisory into Firestore or local store."""
        advisory_id = advisory_data.get("advisory_id") or str(uuid.uuid4())
        advisory_data["advisory_id"] = advisory_id
        if "created_at" not in advisory_data:
            advisory_data["created_at"] = datetime.utcnow().isoformat() + "Z"

        if self.db:
            try:
                doc_ref = self.db.collection(self.ADVISORY_COLLECTION).document(advisory_id)
                doc_ref.set(advisory_data)
                logger.info(f"Advisory record stored in Firestore: {advisory_id}")
                return {"id": advisory_id, "status": "stored_in_firestore"}
            except Exception as e:
                logger.warning(f"Failed to store advisory in Firestore ({e}); storing locally.")

        self._local_advisories_store.append(advisory_data)
        return {"id": advisory_id, "status": "stored_locally"}

    def get_recent_advisories(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Fetches recent generated farmer advisories."""
        if self.db:
            try:
                docs = (
                    self.db.collection(self.ADVISORY_COLLECTION)
                    .order_by("created_at", direction="DESCENDING")
                    .limit(limit)
                    .stream()
                )
                return [doc.to_dict() for doc in docs]
            except Exception as e:
                logger.warning(f"Could not retrieve advisories from Firestore: {e}")

        return list(reversed(self._local_advisories_store))[:limit]

    def delete_advisory_record(self, advisory_id: str) -> bool:
        """Deletes an advisory or analysis record by ID from Firestore and local fallback stores."""
        deleted = False
        if self.db:
            for coll in (self.ADVISORY_COLLECTION, self.COLLECTION_NAME):
                try:
                    doc_ref = self.db.collection(coll).document(advisory_id)
                    if doc_ref.get().exists:
                        doc_ref.delete()
                        deleted = True
                except Exception as e:
                    logger.warning(f"Failed deleting {advisory_id} from Firestore collection {coll}: {e}")

        before_adv = len(self._local_advisories_store)
        self._local_advisories_store = [
            rec for rec in self._local_advisories_store
            if rec.get("advisory_id") != advisory_id and rec.get("id") != advisory_id
        ]
        if len(self._local_advisories_store) < before_adv:
            deleted = True

        before_rec = len(self._local_records_store)
        self._local_records_store = [
            rec for rec in self._local_records_store
            if rec.get("id") != advisory_id and rec.get("analysis_id") != advisory_id
        ]
        if len(self._local_records_store) < before_rec:
            deleted = True

        return deleted

    def check_health(self) -> str:
        if self.db:
            return "connected (Firestore active)"
        if self.is_initialized:
            return f"configured (project: {settings.FIREBASE_PROJECT_ID})"
        return "not_configured"

firebase_service = FirebaseService()
