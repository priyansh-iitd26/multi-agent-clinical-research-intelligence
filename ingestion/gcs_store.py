# saves and loads the documents to and from Storage (GCS or MinIO)
# this is a permanent storage layer for all the raw and parsed docs
# saves the raw API responses to storage bucket as JSON
# saves parsed study and paper records to storage as JSON
# loads the docs back from storage when the agent(s) need them
# lists available docs by prefix - useful for batch processing

# why we save the raw data first ?
# if parser has a bug, the raw originals are safe in storage bucket
# we can re-parse them anytime without re-fetching from the API
# this is called raw zone - processed zone pattern typically used in data engineering

# folder structure expected in the storage bucket
# raw/studies/NCT0089870.json ---> exactly what the API (ClinicalTrials.gov) returned
# raw/papers/9897948.json ---> exactly what PubMed returned
# processed/studies/NCT0089870.json ---> parsed study as JSON
# processed/papers/9897948.json ---> parsed paper as JSON

import json
import asyncio
from typing import Any
from config.settings import settings
from config.logging_config import setup_logging
from ingestion.document_parser import ParsedStudy, ParsedPaper

# For GCS
from google.cloud import storage as gcs_storage

# For MinIO / Local S3
import boto3
from botocore.client import Config

logger = setup_logging(__name__) # here __name__ = "ingestion.gcs_store"

# folder paths inside the storage bucket
PREFIX_RAW_STUDIES = "raw/studies"
PREFIX_RAW_PAPERS = "raw/papers"
PREFIX_PROCESSED_STUDIES = "processed/studies"
PREFIX_PROCESSED_PAPERS = "processed/papers"

# gcs store class
class GCSStore:
    """
    handles saving data to and loading data from Storage.
    Supports both Google Cloud Storage (GCS) and MinIO (Local).

    IMPORTANT — WHY WE USE asyncio.to_thread() THROUGHOUT THIS FILE:

    Cloud storage libraries (both GCS and boto3) are "synchronous" — meaning
    when you ask it to upload a file, your whole program freezes
    and waits until the upload is done before doing anything else.

    But our entire system architecture is built to be "asynchronous" —
    meaning we want our program to be able to do OTHER things
    while waiting for slow operations like uploads to finish.

    asyncio.to_thread() is the bridge between these two worlds.
    It takes a synchronous function (like a storage upload) and runs
    it in a separate background thread, while letting our main
    program keep working on other tasks in the meantime.
    """
    def __init__(self):
        self.mode = settings.storage_mode

        if self.mode == "gcs":
            # get an object to connect to the gcs
            self._client = gcs_storage.Client(project = settings.gcp_project_id)
            # get the reference to the specific bucket
            self._bucket = self._client.bucket(bucket_name = settings.gcs_bucket_name)
            logger.info(
                f"GCSStore initialized (GCS mode)! | "
                f"bucket = {settings.gcs_bucket_name} | "
                f"project = {settings.gcp_project_id}"
            )
        elif self.mode == "local":
            # MinIO uses S3 protocol
            self._client = boto3.client(
                's3',
                endpoint_url=f"http://{settings.minio_endpoint}",
                aws_access_key_id=settings.minio_access_key,
                aws_secret_access_key=settings.minio_secret_key,
                config=Config(signature_version='s3v4'),
                region_name='us-east-1' # MinIO typically ignores this but boto3 requires it
            )
            self._bucket_name = settings.gcs_bucket_name # Use the same bucket name for consistency

            # Ensure bucket exists in MinIO
            try:
                self._client.create_bucket(Bucket=self._bucket_name)
                logger.info(f"Created bucket {self._bucket_name} in MinIO")
            except self._client.exceptions.BucketAlreadyExists:
                pass
            except Exception as e:
                logger.warning(f"Could not create bucket in MinIO: {e}")

            logger.info(f"GCSStore initialized (Local MinIO mode)! | bucket = {self._bucket_name}")

    # save raw study
    async def save_raw_study(
        self,
        nct_id : str,
        raw_data : dict[str, Any]
    ) -> str:
        """
        saves the exact, untouched API response for one study
        call this the moment we receive data from the API —
        before any cleaning or parsing happens

        args:
            nct_id: the study's unique NCT ID, used as the filename
            data:   the raw study dictionary to save

        returns:
            the path inside storage where the file was saved
            Example: "raw/studies/NCT04788680.json"
        """
        target_path = f"{PREFIX_RAW_STUDIES}/{nct_id}.json"

        await self._upload_json(path=target_path, data=raw_data)

        logger.info(f"Saved raw study! | nct_id = {nct_id} | path = {target_path}")
        return target_path

    # save raw paper
    async def save_raw_paper(
        self,
        pmid: str,
        raw_data: dict[str, Any],
    ) -> str:
        """
        saves the exact, untouched API response for one PubMed paper
        same idea as save_raw_study — but for papers
        """

        target_path = f"{PREFIX_RAW_PAPERS}/{pmid}.json"

        await self._upload_json(path = target_path, data = raw_data)

        logger.info(f"Saved raw paper! | pmid = {pmid} | path = {target_path}")
        return target_path

    # save processed (parsed) study
    async def save_parsed_study(
        self,
        study : ParsedStudy
    ) -> str:
        """
        saves the cleaned version of a study — after document_parser.py
        has already processed it into a ParsedStudy type-validated object
        """
        target_path = f"{PREFIX_PROCESSED_STUDIES}/{study.nct_id}.json"

        await self._upload_json(path = target_path, data = study.model_dump())

        logger.info(
            f"Saved parsed study! | nct_id = {study.nct_id} | path = {target_path}"
        )
        return target_path

    # save processed (parsed) paper
    async def save_parsed_paper(
        self,
        paper : ParsedPaper
    ) -> str:
        """
        saves the cleaned version of a PubMed paper — after document_parser.py
        has already processed it into a ParsedPaper type-validated object
        """
        target_path = f"{PREFIX_PROCESSED_PAPERS}/{paper.pmid}.json"

        await self._upload_json(path = target_path, data = paper.model_dump())

        logger.info(
            f"Saved parsed study! | nct_id = {paper.pmid} | path = {target_path}"
        )
        return target_path

    # load a clean study from storage
    async def load_parsed_study(
        self,
        nct_id : str
    ) -> ParsedStudy | None:
        """
        loads a previously saved, cleaned study back from storage
        this is the reverse of save_parsed_study — we use this
        in the processing layer when we need to read studies
        back in to chunk and embed them

        args:
            nct_id: which study to load

        returns:
            a ParsedStudy object (if found)
            None if no study with that NCT ID exists in storage
        """
        source_path = f"{PREFIX_PROCESSED_STUDIES}/{nct_id}.json"

        # download the json text and convert it back to python dict
        # for pydantic type-validation (private helper does this)
        fetched_study_dict = await self._download_json(path = source_path)

        if not fetched_study_dict:
            return None

        # rebuilding Pydantic object from python dict
        # (unpacking into keyword args)
        return ParsedStudy(**fetched_study_dict)

    # list all studies we've already processed
    async def list_processed_studies(self) -> list[str]:
        """
        returns a list of every study's NCT ID currently saved
        in the "processed" folder of our bucket

        we use this later in the processing layer to know exactly
        which studies are available to chunk and embed, without
        needing to ask the database first

        returns:
            a list of NCT ID strings which are already processed
        """
        if self.mode == "gcs":
            blobs = await asyncio.to_thread(
                self._bucket.list_blobs,
                prefix = PREFIX_PROCESSED_STUDIES
            )
            nct_ids = []
            for blob in blobs:
                filename = blob.name.split("/")[-1]
                nct_id = filename.removesuffix(".json")
                if nct_id:
                    nct_ids.append(nct_id)
        else:
            # MinIO / S3
            response = await asyncio.to_thread(
                self._client.list_objects_v2,
                Bucket=self._bucket_name,
                Prefix=PREFIX_PROCESSED_STUDIES
            )
            nct_ids = []
            for obj in response.get('Contents', []):
                key = obj['Key']
                filename = key.split("/")[-1]
                nct_id = filename.removesuffix(".json")
                if nct_id:
                    nct_ids.append(nct_id)

        logger.info(f"Listed processed studies! | count = {len(nct_ids)}")
        return nct_ids

    # private helper: _upload_json()
    async def _upload_json(
        self,
        path : str, # where inside the bucket to save
        data : dict[str, Any] # python dict which we want to save
    ) -> None:
        """
        shared internal method that actually uploads into json format on storage
        args:
            path: destination path inside the storage bucket to save
            data: python dict which we want to save as json
        """
        json_bytes = json.dumps(data, indent=2, default=str).encode("utf-8")

        if self.mode == "gcs":
            # create a reference to where this file will live in GCS
            blob = self._bucket.blob(path)
            # actually upload
            await asyncio.to_thread(
                blob.upload_from_string,
                json_bytes,
                content_type="application/json",
            )
        else:
            # MinIO / S3
            await asyncio.to_thread(
                self._client.put_object,
                Bucket=self._bucket_name,
                Key=path,
                Body=json_bytes,
                ContentType="application/json"
            )

    # private helper: _download_json()
    async def _download_json(
        self,
        path : str
    ) -> dict[str, Any] | None:
        """
        internal method that downloads a file from storage
        and converts it back into a python dict
        """
        try:
            if self.mode == "gcs":
                # pointer / point to the file we want to download
                blob = self._bucket.blob(path)
                # downloading the file's raw content as bytes
                json_bytes = await asyncio.to_thread(blob.download_as_bytes)
            else:
                # MinIO / S3
                response = await asyncio.to_thread(
                    self._client.get_object,
                    Bucket=self._bucket_name,
                    Key=path
                )
                json_bytes = response['Body'].read()

            return json.loads(json_bytes.decode("utf-8"))

        except Exception as e:
            if "404" in str(e) or "Not Found" in str(e):
                logger.warning(f"File not found in storage | path={path}")
            else:
                logger.error(
                    f"Failed to download from storage | path={path} | error={e}"
                )
            return None
