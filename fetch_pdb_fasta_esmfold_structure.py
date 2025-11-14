#!/usr/bin/env python3
"""
Automated PDB Processing and ESM Structure Prediction Script
Processes DUD-E receptor structures: fetch, clean, extract FASTA, predict with ESM
"""

import os
import sys
import time
import logging
import json
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# PyMOL imports
try:
    import pymol
    from pymol import cmd
    pymol.finish_launching(['pymol', '-c'])  # Launch in command-line mode
except ImportError:
    print("ERROR: PyMOL is not available. Please install PyMOL.")
    sys.exit(1)

# Configuration
BASE_DIR = Path(__file__).parent
INPUT_FILE = BASE_DIR / "dude_targets_to_pdb.txt"
CLEANED_PDBS_DIR = BASE_DIR / "cleaned_pdbs"
SEQUENCES_DIR = BASE_DIR / "sequences"
ESM_PREDICTIONS_DIR = BASE_DIR / "esm_predictions"
LOGS_DIR = BASE_DIR / "logs"
CHECKPOINT_FILE = LOGS_DIR / "checkpoint.json"

# ESM API configuration
ESM_API_URL = "https://api.esmatlas.com/foldSequence/v1/pdb/"
MAX_SEQUENCE_LENGTH = 400  # Skip sequences longer than this
API_TIMEOUT = 120  # seconds
RETRY_ATTEMPTS = 3
RETRY_DELAY = 5  # seconds

# Setup logging
LOG_FILE = LOGS_DIR / f"processing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class StructureProcessor:
    """Main class for processing PDB structures"""

    def __init__(self):
        self.stats = {
            'total_targets': 0,
            'pdb_fetched': 0,
            'pdb_failed': 0,
            'fasta_extracted': 0,
            'esm_predicted': 0,
            'esm_failed': 0,
            'sequences_skipped': 0,
        }
        self.failed_pdbs = []
        self.failed_esm = []
        self.skipped_sequences = []
        self.checkpoint = self.load_checkpoint()

    def load_checkpoint(self) -> Dict:
        """Load checkpoint to resume processing"""
        if CHECKPOINT_FILE.exists():
            try:
                with open(CHECKPOINT_FILE, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load checkpoint: {e}")
        return {'completed_pdbs': [], 'completed_esm': []}

    def save_checkpoint(self):
        """Save processing checkpoint"""
        try:
            with open(CHECKPOINT_FILE, 'w') as f:
                json.dump(self.checkpoint, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save checkpoint: {e}")

    def read_targets(self) -> List[Tuple[str, str]]:
        """Read target names and PDB IDs from input file"""
        targets = []
        with open(INPUT_FILE, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Parse format: "TARGET_NAME PDB_ID" (space-separated)
                parts = line.split()
                if len(parts) >= 2:
                    target_name = parts[0]
                    pdb_id = parts[1]
                    targets.append((target_name, pdb_id))
        logger.info(f"Read {len(targets)} targets from {INPUT_FILE}")
        return targets

    def process_pdb(self, target_name: str, pdb_id: str) -> Optional[str]:
        """
        Fetch PDB, clean it, and save
        Returns: path to cleaned PDB file or None if failed
        """
        identifier = f"{target_name}_{pdb_id}"

        # Check if already processed
        if identifier in self.checkpoint['completed_pdbs']:
            logger.info(f"Skipping {identifier} (already processed)")
            output_file = CLEANED_PDBS_DIR / f"{identifier}.pdb"
            if output_file.exists():
                return str(output_file)

        logger.info(f"Processing PDB: {target_name} ({pdb_id})")

        try:
            # Clear previous objects
            cmd.delete('all')

            # Fetch PDB structure
            logger.debug(f"Fetching {pdb_id} from PDB database...")
            cmd.fetch(pdb_id, pdb_id, type='pdb')

            # Remove water molecules
            cmd.remove('resn HOH')

            # Remove non-polymer entities (ligands, ions, etc.)
            cmd.remove('not polymer')

            # Save cleaned PDB
            output_file = CLEANED_PDBS_DIR / f"{identifier}.pdb"
            cmd.save(str(output_file), pdb_id)

            logger.info(f"✓ Saved cleaned PDB: {output_file.name}")
            self.stats['pdb_fetched'] += 1

            # Update checkpoint
            self.checkpoint['completed_pdbs'].append(identifier)
            self.save_checkpoint()

            return str(output_file)

        except Exception as e:
            logger.error(f"✗ Failed to process {identifier}: {e}")
            self.stats['pdb_failed'] += 1
            self.failed_pdbs.append((target_name, pdb_id, str(e)))
            return None

    def extract_fasta(self, target_name: str, pdb_id: str) -> List[Tuple[str, str, str]]:
        """
        Extract FASTA sequences for all chains separately
        Returns: list of (chain_id, sequence, fasta_file_path) tuples
        """
        identifier = f"{target_name}_{pdb_id}"
        logger.info(f"Extracting FASTA sequences for {identifier}")

        fasta_files = []

        try:
            # Check if structure is loaded, if not, load the cleaned PDB
            if pdb_id not in cmd.get_object_list():
                cleaned_pdb = CLEANED_PDBS_DIR / f"{identifier}.pdb"
                if cleaned_pdb.exists():
                    logger.debug(f"Loading structure from {cleaned_pdb}")
                    cmd.load(str(cleaned_pdb), pdb_id)
                else:
                    logger.error(f"Cleaned PDB not found: {cleaned_pdb}")
                    return fasta_files

            # Get all chains
            chains = cmd.get_chains(pdb_id)

            if not chains:
                logger.warning(f"No chains found in {identifier}")
                return fasta_files

            logger.info(f"Found {len(chains)} chain(s): {', '.join(chains)}")

            # Extract sequence for each chain
            for chain_id in chains:
                try:
                    # Get FASTA for this chain
                    selection = f"{pdb_id} and chain {chain_id}"
                    fasta_str = cmd.get_fastastr(selection)

                    if not fasta_str:
                        logger.warning(f"Empty sequence for {identifier} chain {chain_id}")
                        continue

                    # Parse sequence (remove header line and newlines)
                    lines = fasta_str.strip().split('\n')
                    sequence = ''.join(lines[1:]) if len(lines) > 1 else ''

                    if not sequence:
                        logger.warning(f"Empty sequence for {identifier} chain {chain_id}")
                        continue

                    # Create custom FASTA header
                    fasta_content = f">{target_name}_{pdb_id}_chain{chain_id}\n{sequence}\n"

                    # Save FASTA file
                    fasta_file = SEQUENCES_DIR / f"{identifier}_chain{chain_id}.fasta"
                    with open(fasta_file, 'w') as f:
                        f.write(fasta_content)

                    logger.info(f"✓ Saved FASTA: {fasta_file.name} ({len(sequence)} residues)")
                    self.stats['fasta_extracted'] += 1

                    fasta_files.append((chain_id, sequence, str(fasta_file)))

                except Exception as e:
                    logger.error(f"Failed to extract chain {chain_id} from {identifier}: {e}")

            return fasta_files

        except Exception as e:
            logger.error(f"Failed to extract FASTA from {identifier}: {e}")
            return fasta_files

    def predict_esm_structure(self, target_name: str, pdb_id: str, chain_id: str,
                            sequence: str) -> bool:
        """
        Predict structure using ESM API
        Returns: True if successful, False otherwise
        """
        identifier = f"{target_name}_{pdb_id}_chain{chain_id}"

        # Check if already processed
        if identifier in self.checkpoint['completed_esm']:
            logger.info(f"Skipping ESM prediction for {identifier} (already processed)")
            return True

        # Check sequence length
        if len(sequence) > MAX_SEQUENCE_LENGTH:
            logger.warning(f"⊘ Skipping {identifier}: sequence too long ({len(sequence)} > {MAX_SEQUENCE_LENGTH} residues)")
            self.stats['sequences_skipped'] += 1
            self.skipped_sequences.append((target_name, pdb_id, chain_id, len(sequence)))
            return False

        logger.info(f"Predicting ESM structure for {identifier} ({len(sequence)} residues)")

        output_file = ESM_PREDICTIONS_DIR / f"{identifier}_esm.pdb"

        # Try API call with retries
        for attempt in range(RETRY_ATTEMPTS):
            try:
                # Make curl POST request
                curl_cmd = [
                    'curl',
                    '-X', 'POST',
                    '--data', sequence,
                    '--max-time', str(API_TIMEOUT),
                    '--silent',
                    '--show-error',
                    ESM_API_URL
                ]

                logger.debug(f"Attempt {attempt + 1}/{RETRY_ATTEMPTS}: Calling ESM API...")

                result = subprocess.run(
                    curl_cmd,
                    capture_output=True,
                    text=True,
                    timeout=API_TIMEOUT + 10
                )

                if result.returncode == 0 and result.stdout:
                    # Check if response looks like a PDB file
                    if result.stdout.startswith('HEADER') or result.stdout.startswith('ATOM'):
                        # Save predicted structure
                        with open(output_file, 'w') as f:
                            f.write(result.stdout)

                        logger.info(f"✓ Saved ESM prediction: {output_file.name}")
                        self.stats['esm_predicted'] += 1

                        # Update checkpoint
                        self.checkpoint['completed_esm'].append(identifier)
                        self.save_checkpoint()

                        return True
                    else:
                        logger.error(f"API returned non-PDB data: {result.stdout[:200]}")
                        if attempt < RETRY_ATTEMPTS - 1:
                            time.sleep(RETRY_DELAY * (attempt + 1))
                            continue
                else:
                    logger.error(f"Curl failed: {result.stderr}")
                    if attempt < RETRY_ATTEMPTS - 1:
                        time.sleep(RETRY_DELAY * (attempt + 1))
                        continue

            except subprocess.TimeoutExpired:
                logger.error(f"API call timeout for {identifier}")
                if attempt < RETRY_ATTEMPTS - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                    continue

            except Exception as e:
                logger.error(f"ESM prediction failed for {identifier}: {e}")
                if attempt < RETRY_ATTEMPTS - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                    continue

        # All attempts failed
        self.stats['esm_failed'] += 1
        self.failed_esm.append((target_name, pdb_id, chain_id))
        return False

    def generate_summary(self):
        """Generate summary report"""
        logger.info("\n" + "="*70)
        logger.info("PROCESSING SUMMARY")
        logger.info("="*70)
        logger.info(f"Total targets processed: {self.stats['total_targets']}")
        logger.info(f"PDB structures fetched: {self.stats['pdb_fetched']}")
        logger.info(f"PDB fetch failures: {self.stats['pdb_failed']}")
        logger.info(f"FASTA sequences extracted: {self.stats['fasta_extracted']}")
        logger.info(f"ESM predictions successful: {self.stats['esm_predicted']}")
        logger.info(f"ESM predictions failed: {self.stats['esm_failed']}")
        logger.info(f"Sequences skipped (too long): {self.stats['sequences_skipped']}")
        logger.info("="*70)

        # Write detailed summary file
        summary_file = LOGS_DIR / f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        with open(summary_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("DUD-E STRUCTURE PROCESSING SUMMARY\n")
            f.write("="*70 + "\n\n")

            f.write("STATISTICS:\n")
            f.write("-"*70 + "\n")
            for key, value in self.stats.items():
                f.write(f"{key:30s}: {value}\n")
            f.write("\n")

            if self.failed_pdbs:
                f.write(f"FAILED PDB FETCHES ({len(self.failed_pdbs)}):\n")
                f.write("-"*70 + "\n")
                for target, pdb_id, error in self.failed_pdbs:
                    f.write(f"  {target:10s} {pdb_id:6s} - {error}\n")
                f.write("\n")

            if self.skipped_sequences:
                f.write(f"SKIPPED SEQUENCES - TOO LONG ({len(self.skipped_sequences)}):\n")
                f.write("-"*70 + "\n")
                for target, pdb_id, chain, length in self.skipped_sequences:
                    f.write(f"  {target:10s} {pdb_id:6s} chain {chain} - {length} residues\n")
                f.write("\n")

            if self.failed_esm:
                f.write(f"FAILED ESM PREDICTIONS ({len(self.failed_esm)}):\n")
                f.write("-"*70 + "\n")
                for target, pdb_id, chain in self.failed_esm:
                    f.write(f"  {target:10s} {pdb_id:6s} chain {chain}\n")
                f.write("\n")

        logger.info(f"Detailed summary saved to: {summary_file}")

    def run(self):
        """Main processing pipeline"""
        logger.info("="*70)
        logger.info("Starting DUD-E Structure Processing Pipeline")
        logger.info("="*70)
        logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"Log file: {LOG_FILE}")
        logger.info("")

        # Read targets
        targets = self.read_targets()
        self.stats['total_targets'] = len(targets)

        if not targets:
            logger.error("No targets found in input file!")
            return

        # Phase 1: Process all PDBs
        logger.info("\n" + "="*70)
        logger.info("PHASE 1: PyMOL Processing (Fetch, Clean, Extract FASTA)")
        logger.info("="*70 + "\n")

        fasta_data = []  # Store (target_name, pdb_id, chain_id, sequence, fasta_file)

        for i, (target_name, pdb_id) in enumerate(targets, 1):
            logger.info(f"\n[{i}/{len(targets)}] Processing {target_name} ({pdb_id})")

            # Fetch and clean PDB
            pdb_file = self.process_pdb(target_name, pdb_id)

            if pdb_file:
                # Extract FASTA sequences for all chains
                fasta_files = self.extract_fasta(target_name, pdb_id)
                for chain_id, sequence, fasta_file in fasta_files:
                    fasta_data.append((target_name, pdb_id, chain_id, sequence, fasta_file))

        # Phase 2: ESM predictions
        logger.info("\n" + "="*70)
        logger.info("PHASE 2: ESM Structure Predictions")
        logger.info("="*70)
        logger.info(f"Total sequences to process: {len(fasta_data)}\n")

        for i, (target_name, pdb_id, chain_id, sequence, fasta_file) in enumerate(fasta_data, 1):
            logger.info(f"\n[{i}/{len(fasta_data)}] ESM prediction for {target_name}_{pdb_id}_chain{chain_id}")
            self.predict_esm_structure(target_name, pdb_id, chain_id, sequence)

            # Small delay between API calls to be respectful
            if i < len(fasta_data):
                time.sleep(1)

        # Generate summary
        logger.info("\n")
        self.generate_summary()

        logger.info("\n" + "="*70)
        logger.info("Processing Complete!")
        logger.info("="*70)


def main():
    """Main entry point"""
    processor = StructureProcessor()

    try:
        processor.run()
    except KeyboardInterrupt:
        logger.warning("\n\nProcessing interrupted by user!")
        logger.info("Progress has been saved. Run again to resume.")
        processor.generate_summary()
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        processor.generate_summary()
        sys.exit(1)
    finally:
        # Clean up PyMOL
        cmd.quit()


if __name__ == "__main__":
    main()
