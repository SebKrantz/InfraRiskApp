"""
Hazard layers endpoints
"""

import logging
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pathlib import Path
from typing import Dict, Optional, Tuple
import pandas as pd
import hashlib
import math
import re
import csv

from app.config import settings

router = APIRouter()

# Module-level cache for parsed hazard data
_hazards_cache: Optional[Dict[str, Dict]] = None

# Module-level cache for hazard statistics (min, max) as tuples
_hazard_stats_cache: Dict[str, Tuple[float, float]] = {}


def generate_id_from_name(name: str) -> str:
    """Generate a unique ID from hazard name by creating a slug"""
    # Convert to lowercase and replace spaces/special chars with underscores
    slug = re.sub(r'[^a-z0-9]+', '_', name.lower().strip())
    # Remove leading/trailing underscores
    slug = slug.strip('_')
    # Long display names can share the same first ~50 characters (e.g. three
    # "Susceptibility Class of Landslides Triggered By Precipitation - …" layers),
    # which must not collapse to one ID in hazards_dict.
    max_len = 128
    if not slug:
        return hashlib.md5(name.encode()).hexdigest()[:12]
    if len(slug) > max_len:
        digest = hashlib.md5(name.encode()).hexdigest()[:10]
        return f"{slug[: max_len - 11]}_{digest}"
    return slug


def _read_hazard_csv(csv_path: Path) -> pd.DataFrame:
    """
    Reads hazard_layers.csv with delimiter and encoding detection.

    Project convention is semicolon-separated (GIRI-style). csv.Sniffer() often
    mis-detects (e.g. '_' from URLs/text), so we try explicit separators and
    encodings before falling back to sniffing.
    """
    column_mapping = {
        'url': 'dataset_url',
        'link': 'dataset_url',
        'background': 'background_paper',
        'metadata_url': 'background_paper',
    }

    def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
        raw = raw.copy()
        # Excel/UTF-8 BOM and stray zero-width chars on header names
        raw.columns = (
            raw.columns.astype(str)
            .str.strip()
            .str.replace('\ufeff', '', regex=False)
            .str.replace('\u200b', '', regex=False)
            .str.lower()
        )
        return raw.rename(columns=column_mapping)

    required = {'hazard', 'dataset_url'}
    encodings = ('utf-8-sig', 'utf-8', 'latin-1', 'cp1252')
    separators = (';', ',', '\t')

    for encoding in encodings:
        for sep in separators:
            try:
                df = _normalize(
                    pd.read_csv(csv_path, sep=sep, encoding=encoding, engine='python')
                )
                if required.issubset(df.columns):
                    return df
            except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, OSError):
                continue

    # Last resort: sniff delimiter — validate columns; Sniffer is unreliable on messy rows
    for encoding in encodings:
        try:
            with open(csv_path, 'r', newline='', encoding=encoding) as f:
                sample = f.read(8192)
                dialect = csv.Sniffer().sniff(sample)
                df = _normalize(
                    pd.read_csv(csv_path, sep=dialect.delimiter, encoding=encoding, engine='python')
                )
                if required.issubset(df.columns):
                    return df
        except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, OSError):
            continue

    # Help callers debug: show what the header line looks like with default encoding
    try:
        first = csv_path.read_text(encoding='utf-8-sig', errors='replace').splitlines()[:3]
        preview = ' | '.join(line[:120] for line in first if line.strip())
    except OSError:
        preview = '(could not read file preview)'

    raise ValueError(
        'Could not parse hazard_layers.csv: no encoding/separator pair produced columns '
        '"hazard" and "dataset_url". Use a header row with those names (semicolon- or comma-separated). '
        f'File preview: {preview!r}'
    )


def load_hazards_dict() -> Dict[str, Dict]:
    """
    Load hazard_layers.csv and return as Dict[str, Dict] where:
    - Outer dict keys are hazard_id (generated from hazard name)
    - Inner dict contains CSV row data with column names as keys
    
    Caches the result in module-level _hazards_cache.
    """
    global _hazards_cache
    
    # Return cached data if available
    if _hazards_cache is not None:
        return _hazards_cache
    
    csv_path = settings.HAZARD_LAYERS_CSV
    
    if not csv_path.exists():
        _hazards_cache = {}
        return _hazards_cache
    
    try:
        # Read CSV with robust delimiter detection
        df = _read_hazard_csv(csv_path)
        
        # Validate required columns (belt-and-suspenders after _read_hazard_csv)
        required_cols = ["hazard", "dataset_url"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            found = ", ".join(str(c) for c in df.columns)
            raise ValueError(
                f"hazard_layers.csv missing required columns: {', '.join(missing_cols)}. "
                f"Found columns: [{found}]. Expected a header with hazard and dataset_url."
            )
        
        # Build dict of dicts keyed by hazard_id
        hazards_dict = {}
        for _, row in df.iterrows():
            hazard_name = str(row["hazard"]).strip()
            hazard_id = generate_id_from_name(hazard_name)
            
            # Create inner dict with all CSV columns as keys
            hazard_data = {}
            for col in df.columns:
                value = row[col]
                if pd.notna(value):
                    hazard_data[col] = str(value).strip()
                else:
                    hazard_data[col] = None
            
            # Ensure required fields are present
            hazard_data["hazard_id"] = hazard_id  # Add generated ID for convenience
            
            hazards_dict[hazard_id] = hazard_data
        
        # Cache the result
        _hazards_cache = hazards_dict
        return hazards_dict
        
    except pd.errors.EmptyDataError:
        _hazards_cache = {}
        return _hazards_cache
    except Exception as e:
        raise ValueError(f"Error reading hazard_layers.csv: {str(e)}")


def nodata_below(hazard: Optional[Dict]) -> Optional[float]:
    """The intensity under which a cell of this layer carries no data, as its
    catalogue row documents it (`nodata_below`, in the layer's unit); None when
    the catalogue says nothing, which is every layer but the PGA ones."""
    try:
        value = float((hazard or {}).get("nodata_below"))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def climate_related(hazard: Optional[Dict]) -> Optional[bool]:
    """Whether the catalogue row marks the layer as a climate hazard (flood,
    cyclone wind, drought, rain-triggered landslides: True) or a geophysical one
    (earthquakes and the landslides they trigger: False); None for the layers that
    are exposure, not a hazard, and wherever the column says nothing readable."""
    value = str((hazard or {}).get("climate_related")).strip().lower()
    return {"true": True, "false": False}.get(value)


def nodata_note(hazard: Optional[Dict], threshold: Optional[float]) -> str:
    """What no data means for this layer and threshold, in a sentence for a result.

    No-data cells are always counted as not exposed. Where the catalogue says a
    cell is empty because it lies below the layer's minimum, that is a known
    "not exposed" only if the threshold is above the minimum; below it the
    no-data share could be exposed and is unquantified.
    """
    floor = nodata_below(hazard)
    if floor is None:
        return "no data — hazard unknown here; counted as not exposed"
    unit = str((hazard or {}).get("unit") or "").strip()
    unit = f" {unit}" if unit and len(unit) <= 24 else ""
    below = f"no data = below {floor:g}{unit} (the layer's minimum)"
    if threshold is not None and threshold >= floor:
        return f"{below}, under the threshold of {threshold:g}; treated as not exposed"
    given = "no threshold, so any intensity > 0" if threshold is None else f"the threshold of {threshold:g}"
    return (
        f"{below}, but {given} is not above that, so the no-data part could be "
        "exposed; it is counted as not exposed here (unquantified, not zero)"
    )


def clear_hazards_cache():
    """Clear the hazards cache (useful for testing or when CSV is updated)"""
    global _hazards_cache
    _hazards_cache = None


def get_hazard_stats_cached(hazard_id: str) -> Optional[Tuple[float, float]]:
    """
    Get cached hazard statistics (min, max) for a hazard layer.
    Returns None if stats are not cached yet, otherwise returns (min, max) tuple.
    """
    return _hazard_stats_cache.get(hazard_id)


@router.get("/hazards")
async def get_hazards():
    """
    Get list of available hazard layers from hazard_layers.csv
    
    Expected CSV format (semicolon-delimited):
    - hazard: display name (used to generate id)
    - dataset_url: URL or path to COG GeoTIFF
    - description: optional description
    - background_paper: optional metadata/background paper URL or path
    """
    try:
        hazards_dict = load_hazards_dict()
        
        # Convert to list format for API response
        hazards = []
        for hazard_id, hazard_data in hazards_dict.items():
            hazard = {
                "id": hazard_id,
                "name": hazard_data.get("hazard", ""),
                "url": hazard_data.get("dataset_url", "")
            }
            
            # Add optional fields if present
            if hazard_data.get("description"):
                hazard["description"] = hazard_data["description"]
            
            if hazard_data.get("background_paper"):
                hazard["metadata"] = hazard_data["background_paper"]

            # Surface unit from CSV if present (used by frontend for labels)
            if hazard_data.get("unit"):
                hazard["unit"] = hazard_data["unit"]

            if hazard_data.get("category"):
                hazard["category"] = hazard_data["category"]

            hazard["climate_related"] = climate_related(hazard_data)
            
            hazards.append(hazard)
        
        return JSONResponse(content={
            "hazards": hazards,
            "count": len(hazards)
        })
        
    except ValueError as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error reading hazard_layers.csv: {str(e)}"
        )


@router.get("/hazards/{hazard_id}")
async def get_hazard_info(hazard_id: str):
    """Get detailed information about a specific hazard layer"""
    try:
        hazards_dict = load_hazards_dict()
        
        if hazard_id not in hazards_dict:
            raise HTTPException(status_code=404, detail=f"Hazard layer '{hazard_id}' not found")
        
        hazard_data = hazards_dict[hazard_id]
        
        hazard_info = {
            "id": hazard_id,
            "name": hazard_data.get("hazard", ""),
            "url": hazard_data.get("dataset_url", "")
        }
        
        # Add optional fields
        if hazard_data.get("description"):
            hazard_info["description"] = hazard_data["description"]
        
        if hazard_data.get("background_paper"):
            hazard_info["metadata"] = hazard_data["background_paper"]

        # Include unit field for detailed hazard info as well
        if hazard_data.get("unit"):
            hazard_info["unit"] = hazard_data["unit"]

        if hazard_data.get("category"):
            hazard_info["category"] = hazard_data["category"]

        hazard_info["climate_related"] = climate_related(hazard_data)
        
        return JSONResponse(content=hazard_info)
        
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error reading hazard layer: {str(e)}"
        )


def _raster_intensity_min_max(src) -> Optional[Tuple[float, float]]:
    """
    Min/max for hazard colormap scaling.

    Uses embedded GDAL STATISTICS_* tags when present (no pixel I/O), otherwise
    GDAL approximate statistics (overview-based scan, no full-raster download).
    """
    import math

    tags = src.tags(1)
    tag_min = tags.get("STATISTICS_MINIMUM")
    tag_max = tags.get("STATISTICS_MAXIMUM")
    if tag_min is not None and tag_max is not None:
        min_val, max_val = float(tag_min), float(tag_max)
    else:
        if hasattr(src, "stats"):
            st = src.stats(indexes=1, approx=True)[0]
        else:
            st = src.statistics(1, approx=True)
        min_val, max_val = float(st.min), float(st.max)

    if math.isnan(min_val) or math.isnan(max_val) or max_val < min_val:
        return None
    if min_val >= 1e15 or max_val >= 1e15:
        return None
    return min_val, max_val


@router.get("/hazards/{hazard_id}/stats")
def get_hazard_stats(hazard_id: str):
    """Get statistics (min, max) for a hazard raster. A plain def: opening a
    remote COG blocks, so FastAPI runs it on a worker thread."""
    import rasterio
    import numpy as np
    
    try:
        hazards_dict = load_hazards_dict()
        
        if hazard_id not in hazards_dict:
            raise HTTPException(status_code=404, detail=f"Hazard layer '{hazard_id}' not found")
        
        hazard_data = hazards_dict[hazard_id]
        cog_url = hazard_data.get("dataset_url", "")
        
        if not cog_url:
            raise HTTPException(status_code=500, detail="Hazard layer missing dataset_url")
        
        last_error: Optional[Exception] = None
        try:
            with rasterio.open(cog_url) as src:
                stats = _raster_intensity_min_max(src)
                if stats is not None:
                    min_val, max_val = stats
                    _hazard_stats_cache[hazard_id] = (np.sqrt(min_val), np.sqrt(max_val))
                    return JSONResponse(content={"min": min_val, "max": max_val})
        except Exception as e:
            last_error = e

        # Fallback so UI and tiles still load (colormap scale may be wrong)
        _hazard_stats_cache[hazard_id] = (0.0, 1.0)
        if last_error is not None:
            logging.getLogger(__name__).warning(
                "Raster stats read failed, using fallback min=0 max=1: %s",
                last_error,
                exc_info=True,
            )
        return JSONResponse(content={"min": 0, "max": 1})
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error getting hazard statistics: {str(e)}"
        )

