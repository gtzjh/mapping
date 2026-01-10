import csv, logging, time, sys
from pathlib import Path
import requests
import pandas as pd
from fake_useragent import UserAgent
from tenacity import retry, stop_after_attempt, wait_fixed, RetryError

# Configuration
BASE_URL = "https://api.gbif.org/v1"
SEARCH_LIMIT = 1000     # Max results per page
MAX_OFFSET = 100000     # GBIF API limit

# Setup paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_ROOT / "data" / "Pollination.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / ".logs"
STANDARDIZED_OUTPUT = OUTPUT_DIR / "list_standardized_taxon.csv"
EXPANDED_OUTPUT = OUTPUT_DIR / "list_species.csv"
LOG_FILE = LOG_DIR / "step1_gbif_species_query.log"


# =================================================================================================
@retry(stop=stop_after_attempt(3), wait=wait_fixed(8))
def _make_request_with_retry(url, params, headers):
    """Core request function with retry logic"""
    response = requests.get(url, params=params, headers=headers, timeout=30)
    
    if response.status_code == 200:
        return response
    else:
        logging.warning(f"HTTP error {response.status_code}: {url}, retrying...")
        raise Exception(f"HTTP {response.status_code}")


def _make_request(url, params=None):
    """
    Make HTTP request with automatic retry logic using tenacity
    
    Args:
        url: API endpoint URL
        params: Query parameters
        
    Returns:
        Response object or None if all retries failed
    """
    ua = UserAgent()
    headers = {'User-Agent': ua.random}
    
    try:
        return _make_request_with_retry(url, params, headers)
    except (RetryError, Exception) as e:
        logging.error(f"All retries failed for {url}: {e}")
        return None
# =================================================================================================

def _standardize_name(raw_name):
    """
    Call GBIF /v1/species/match API to standardize a name
    
    Args:
        raw_name: Original species name to match
        
    Returns:
        Dictionary with standardization results:
        {
            'raw_name': str,
            'gbif_key': int or None,
            'standardized_name': str or None,
            'rank': str or None,
            'status': str,
            'match_type': str or None
        }
    """
    logging.info(f"  Matching: {raw_name}")
    
    # Initialize result structure
    result = {
        'raw_name': raw_name,
        'gbif_key': None,
        'standardized_name': None,
        'rank': None,
        'status': 'NOT_FOUND',
        'match_type': None
    }
    
    # Make API request
    url = f"{BASE_URL}/species/match"
    params = {'name': raw_name, 'kingdom': 'Plantae'}
    
    response = _make_request(url, params)
    
    if response is None:
        logging.error(f"Failed to match: {raw_name}")
        return result
    
    try:
        data = response.json()
    except ValueError:
        logging.error(f"Invalid JSON response for: {raw_name}")
        return result
    
    # Check match type
    match_type = data.get('matchType')
    result['match_type'] = match_type
    
    if match_type == 'NONE':
        logging.error(f"No match found for: {raw_name}")
        result['status'] = 'NOT_FOUND'
        return result
    
    # Process based on taxonomic status
    status = data.get('status')
    
    if status == 'ACCEPTED':
        result['status'] = 'ACCEPTED'
        result['gbif_key'] = data.get('usageKey')
        result['standardized_name'] = data.get('canonicalName')
        result['rank'] = data.get('rank')
        logging.info(f"  ✓ Matched as ACCEPTED: {result['standardized_name']} (key: {result['gbif_key']}, rank: {result['rank']})")
        
    elif status == 'SYNONYM':
        result['status'] = 'SYNONYM'
        result['gbif_key'] = data.get('acceptedUsageKey') or data.get('acceptedKey')
        result['standardized_name'] = data.get('accepted')
        result['rank'] = data.get('rank')
        logging.info(f"  ✓ Resolved SYNONYM to: {result['standardized_name']} (key: {result['gbif_key']}, rank: {result['rank']})")
    
    elif status == 'DOUBTFUL':
        result['status'] = 'DOUBTFUL'
        result['gbif_key'] = data.get('usageKey')
        result['standardized_name'] = data.get('canonicalName')
        result['rank'] = data.get('rank')
        logging.info(f"  ⚠ Matched as DOUBTFUL: {result['standardized_name']} (key: {result['gbif_key']}, rank: {result['rank']})")
    
    return result


def _search_genus_under_family(family_key, family_name):
    """
    Find all GENUS (genera) under a FAMILY using GBIF childrenAll API
    
    This function uses the /species/{usageKey}/childrenAll endpoint to retrieve
    all descendants of a family, then filters to keep only GENUS rank taxa.
    
    Args:
        family_key: GBIF usageKey of the family taxon
        family_name: Scientific name of the family
        
    Returns:
        List of genus records with the following structure:
        [{
            'family_key': int,
            'family_name': str,
            'genus_key': int,
            'genus_name': str
        }, ...]
    """
    logging.info(f"Finding GENUS under FAMILY '{family_name}' (key: {family_key})")
    
    all_genera = []
    
    # Paginate through all children of the FAMILY
    url = f"{BASE_URL}/species/{family_key}/childrenAll"
    response = _make_request(url)
    
    # Check if request failed
    if response is None:
        logging.error(f"Failed to retrieve children for FAMILY: {family_name}")
        return []
    
    # Parse JSON response
    try:
        results = response.json()
    except ValueError:
        logging.error(f"Invalid JSON response for: {family_name}")
        return []
    
    # Filter and collect GENUS-rank taxa only
    for taxon in results:
        if taxon.get('rank') == 'GENUS':
            genus_record = {
                'family_key': family_key,
                'family_name': family_name,
                'genus_key': taxon.get('key'),
                'genus_name': taxon.get('name')
            }
            all_genera.append(genus_record)

    logging.info(f"  ✓ Found {len(all_genera)} GENUS taxa under FAMILY {family_name}")
        
    return all_genera


def _search_species_under_genus(genus_key, genus_name):
    """
    Search for all SPECIES descendants under a GENUS taxon
    
    Args:
        genus_key: GBIF key of the parent taxon (GENUS level)
        genus_name: Name of the parent taxon (GENUS name)
        
    Returns:
        List of species records with detailed information
    """
    logging.info(f"Searching descendant SPECIES for GENUS '{genus_name}' (key: {genus_key})")
    
    all_species = []
    offset = 0
    
    # Paginate through all SPECIES under this GENUS
    while True:
        # Check offset limit
        if offset > MAX_OFFSET:
            logging.error(f"  ✗ Offset exceeds {MAX_OFFSET} limit. Stopping pagination.")
            break
        
        # Make API request
        url = f"{BASE_URL}/species/search"
        params = {
            'highertaxon_key': genus_key,
            'rank': 'SPECIES',
            'kingdom': 'Plantae',
            'limit': SEARCH_LIMIT,
            'offset': offset
        }
        
        # Execute request
        response = _make_request(url, params)
        
        # Check if request failed
        if response is None:
            logging.error(f"Failed to retrieve species for GENUS: {genus_name} at offset {offset}")
            break
        
        # Parse JSON response
        try:
            data = response.json()
        except ValueError:
            logging.error(f"Invalid JSON response for: {genus_name} at offset {offset}")
            break
        
        results = data.get('results', [])
        
        # Process each species and create detailed records
        for taxon in results:
            # Remove the species that is extinct
            if taxon.get('extinct'):
                continue
            species_record = {
                # "taxonID": taxon.get("taxonID"),
                # "datasetKey": taxon.get("datasetKey"),
                "familyKey": taxon.get('familyKey'),
                "family": taxon.get('family'),
                "genusKey": taxon.get('genusKey'),
                "genus": taxon.get('genus'),
                "speciesKey": taxon.get('key'),
                "species": taxon.get('species'),
                "scientificName": taxon.get('scientificName'),
                "taxonomicStatus": taxon.get('taxonomicStatus', '')
            }
            all_species.append(species_record)
        
        # Check if we've reached the end
        end_of_records = data.get('endOfRecords', False)
        if end_of_records:
            break
        
        # Prepare for next page
        offset += SEARCH_LIMIT
    
    logging.info(f"✓ Found {len(all_species)} SPECIES taxa")
    
    return all_species


def process_standardization(input_pollination_file):
    """
    Phase 1: Read CSV and standardize all names
    
    Args:
        input_pollination_file: Path to input pollination file
        
    Returns:
        List of standardized records
    """
    logging.info("PHASE 1: TAXON NAME STANDARDIZATION")
    
    # =================================================================================================================
    # Read the input Pollination.xlsx
    family_names = pd.read_excel(input_pollination_file, sheet_name="Family")["Family"].tolist()
    genus_names = pd.read_excel(input_pollination_file, sheet_name="Genus")["Genus"].tolist()
    raw_names = family_names + genus_names
    # =================================================================================================================
    
    # =================================================================================================================
    # Process each name
    standardized_list = []
    for idx, raw_name in enumerate(raw_names, 1):
        logging.info(f"[{idx}/{len(raw_names)}] Processing: {raw_name}")
        
        result = _standardize_name(raw_name)
        standardized_list.append(result)
    # =================================================================================================================
    
    # =================================================================================================================
    # Expand FAMILY-level taxa to GENUS
    logging.info(f"\nEXPANDING FAMILY TAXA TO GENUS")
    
    # Filter out FAMILY records
    list_family_names = [r for r in standardized_list if r['rank'] == 'FAMILY' and r['gbif_key'] is not None]
    logging.info(f"Found {len(list_family_names)} FAMILY taxa to expand")

    # Remove the FAMILY records from the standardized_list
    list_genus_names = [r for r in standardized_list if r['rank'] != 'FAMILY']

    # Expand each FAMILY to GENUS
    all_expanded_genera = []
    for idx, family_record in enumerate(list_family_names, 1):
        family_key = family_record['gbif_key']
        family_name = family_record['standardized_name']
        
        logging.info(f"[{idx}/{len(list_family_names)}] Expanding FAMILY: {family_name}")
        
        # Get all genera under this family
        genera_list = _search_genus_under_family(family_key, family_name)
        
        # Transform genus records to match standardized_list format
        for genus in genera_list:
            genus_record = {
                'raw_name': genus['genus_name'],
                'gbif_key': genus['genus_key'],
                'standardized_name': genus['genus_name'],
                'rank': 'GENUS',
                'status': 'EXPANDED_FROM_FAMILY',
                'match_type': 'EXPANDED_FROM_FAMILY'
            }
            all_expanded_genera.append(genus_record)

    # Merge expanded genera back into standardized_list
    standardized_list = list_genus_names + all_expanded_genera
    # =================================================================================================================
    
    # =================================================================================================================
    # Deduplicate based on gbif_key
    before_dedup = len(standardized_list)
    seen_keys = {}
    deduplicated_list = []
    
    for record in standardized_list:
        gbif_key = record.get('gbif_key')
        if gbif_key is not None and gbif_key not in seen_keys:
            seen_keys[gbif_key] = True
            deduplicated_list.append(record)
        elif gbif_key is None:
            # Keep records without gbif_key (e.g., NOT_FOUND entries)
            deduplicated_list.append(record)
    
    standardized_list = deduplicated_list
    after_dedup = len(standardized_list)
    duplicates_removed = before_dedup - after_dedup
    
    if duplicates_removed > 0:
        logging.info(f"\nRemoved {duplicates_removed} duplicate entries based on gbif_key")
    # =================================================================================================================
    
    # =================================================================================================================
    # Write results to CSV
    try:
        with open(STANDARDIZED_OUTPUT, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['raw_name', 'gbif_key', 'standardized_name', 'rank', 'status', 'match_type']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(standardized_list)

    except Exception as e:
        logging.error(f"Failed to write standardized output: {e}")
    # =================================================================================================================
    
    # =================================================================================================================
    # Summary statistics
    expanded_from_family = sum(1 for r in standardized_list if r['status'] == 'EXPANDED_FROM_FAMILY')
    
    logging.info(f"\nTotal names processed: {len(standardized_list)}")
    logging.info(f"\nExpanded from FAMILY: {expanded_from_family} (from {len(list_family_names)} FAMILY taxa)\n")
    # =================================================================================================================
    
    return standardized_list


def get_species_list_from_genus(standardized_list):
    """
    Phase 2: Expand FAMILY/GENUS to species
    
    Args:
        standardized_list: List of standardized records from Phase 1
        
    Returns:
        List of species records
    """
    logging.info("PHASE 2: HIERARCHICAL EXPANSION")
    
    # Filter valid records
    parent_taxa = [
        record for record in standardized_list
        # if record['rank'] == 'GENUS' and record['gbif_key'] is not None
        if record['gbif_key'] is not None
    ]
    logging.info(f"Found {len(parent_taxa)} genus taxa to expand")
    
    # Process each parent taxon
    all_species = []
    for idx, parent in enumerate(parent_taxa, 1):
        logging.info(f"[{idx}/{len(parent_taxa)}] Expanding {parent['rank']}: {parent['standardized_name']}")
        
        descendants = _search_species_under_genus(
            parent['gbif_key'],
            parent['standardized_name'],
        )
        
        all_species.extend(descendants)
    
    # Write results to CSV
    try:
        with open(EXPANDED_OUTPUT, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['familyKey', 'family', 'genusKey', 'genus', 'speciesKey', 'species', 'scientificName', 'taxonomicStatus']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_species)
        
        logging.info(f"✓ Expanded species written to: {EXPANDED_OUTPUT}")
    except Exception as e:
        logging.error(f"Failed to write expanded output: {e}")
    
    # Summary statistics
    logging.info("PHASE 2 SUMMARY")
    logging.info(f"Total parent taxa expanded: {len(parent_taxa)}")
    logging.info(f"Total species found: {len(all_species)}")
    
    return all_species


if __name__ == "__main__":
    """Main execution flow"""
    # Setup logging
    LOG_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(LOG_FILE, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    # Check input file exists
    if not INPUT_FILE.exists():
        logging.error(f"Input file not found: {INPUT_FILE}")
        sys.exit(1)
    
    start_time = time.monotonic()
    
    try:
        # Phase 1: Expand all family to genus, standardize all genus names
        standardized_list = process_standardization(INPUT_FILE)
        
        # Phase 2: Get species list from the standard genus name list
        expanded_list = get_species_list_from_genus(standardized_list)
        
        # Summary
        elapsed_time = time.monotonic() - start_time

        logging.info(f"Total execution time: {elapsed_time:.2f} seconds")
        logging.info(f'Total species found: {len(expanded_list)}')
        
    except Exception as e:
        logging.error(f" Unexpected error: {e}", exc_info=True)
        sys.exit(1)

