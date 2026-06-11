#!/usr/bin/env python3
"""
Collect UniProt annotations for RT sequences
"""

import csv
import json
import time
import requests
from pathlib import Path
from typing import Dict, List, Optional
import re

# UniProt REST API base URL
UNIPROT_API = "https://rest.uniprot.org"

def search_uniprot(rt_name: str, max_results: int = 5) -> List[Dict]:
    """Search UniProt for RT entries"""
    # Clean RT name for search
    clean_name = rt_name.replace("-RT", "").replace("_", " ")
    
    # Try multiple search strategies
    search_queries = [
        f"{clean_name} reverse transcriptase",
        f"{clean_name} RT",
        clean_name
    ]
    
    results = []
    for query in search_queries:
        try:
            url = f"{UNIPROT_API}/uniprotkb/search"
            params = {
                "query": query,
                "format": "json",
                "size": max_results
            }
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                if data.get("results"):
                    results.extend(data["results"])
                    if len(results) >= max_results:
                        break
            
            time.sleep(0.5)  # Rate limiting
            
        except Exception as e:
            print(f"  Error searching '{query}': {e}")
            continue
    
    return results[:max_results]

def extract_annotation(entry: Dict) -> Dict:
    """Extract relevant fields from UniProt entry"""
    annotation = {
        "uniprot_id": entry.get("primaryAccession", ""),
        "protein_name": "",
        "organism": "",
        "sequence_length": 0,
        "rt_domain": "",
        "rnase_h_domain": "",
        "active_sites": "",
        "catalytic_residues": "",
        "temperature_annotations": "",
        "ph_annotations": "",
        "function_description": "",
        "kinetic_parameters": ""
    }
    
    # Protein name
    if "proteinDescription" in entry:
        rec_name = entry["proteinDescription"].get("recommendedName", {})
        if rec_name:
            annotation["protein_name"] = rec_name.get("fullName", {}).get("value", "")
    
    # Organism
    if "organism" in entry:
        annotation["organism"] = entry["organism"].get("scientificName", "")
    
    # Sequence length
    if "sequence" in entry:
        annotation["sequence_length"] = entry["sequence"].get("length", 0)
    
    # Domain annotations
    domains = []
    rnase_domains = []
    if "features" in entry:
        for feature in entry["features"]:
            feat_type = feature.get("type", "")
            description = feature.get("description", "")
            
            if feat_type == "Domain":
                if "reverse transcriptase" in description.lower() or "RT" in description:
                    location = feature.get("location", {})
                    start = location.get("start", {}).get("value", "")
                    end = location.get("end", {}).get("value", "")
                    domains.append(f"{description} ({start}-{end})")
                
                if "RNase H" in description or "ribonuclease H" in description.lower():
                    location = feature.get("location", {})
                    start = location.get("start", {}).get("value", "")
                    end = location.get("end", {}).get("value", "")
                    rnase_domains.append(f"{description} ({start}-{end})")
    
    annotation["rt_domain"] = "; ".join(domains) if domains else ""
    annotation["rnase_h_domain"] = "; ".join(rnase_domains) if rnase_domains else ""
    
    # Active sites and catalytic residues
    active_sites = []
    catalytic = []
    if "features" in entry:
        for feature in entry["features"]:
            feat_type = feature.get("type", "")
            description = feature.get("description", "")
            
            if feat_type == "Active site":
                location = feature.get("location", {})
                pos = location.get("start", {}).get("value", "")
                active_sites.append(f"{pos}: {description}")
            
            if feat_type == "Binding site" and "catalytic" in description.lower():
                location = feature.get("location", {})
                pos = location.get("start", {}).get("value", "")
                catalytic.append(f"{pos}: {description}")
    
    annotation["active_sites"] = "; ".join(active_sites) if active_sites else ""
    annotation["catalytic_residues"] = "; ".join(catalytic) if catalytic else ""
    
    # Function description
    if "comments" in entry:
        for comment in entry["comments"]:
            if comment.get("commentType") == "FUNCTION":
                texts = comment.get("texts", [])
                if texts:
                    annotation["function_description"] = texts[0].get("value", "")
                    break
            
            # Look for kinetic parameters
            if comment.get("commentType") == "BIOPHYSICOCHEMICAL PROPERTIES":
                kinetics = comment.get("kineticParameters", {})
                if kinetics:
                    annotation["kinetic_parameters"] = str(kinetics)
                
                # Temperature and pH
                temp_dep = comment.get("temperatureDependence", {})
                if temp_dep:
                    annotation["temperature_annotations"] = str(temp_dep)
                
                ph_dep = comment.get("phDependence", {})
                if ph_dep:
                    annotation["ph_annotations"] = str(ph_dep)
    
    return annotation

def main():
    # Paths
    input_csv = Path("/Users/zsj/.openclaw/workspace/retroviral_wall_challenge/data/raw/rt_sequences.csv")
    output_csv = Path("/Users/zsj/.openclaw/workspace/retroviral_wall_challenge/data/external/uniprot_rt_annotations.csv")
    report_path = Path("/Users/zsj/.openclaw/workspace/retroviral_wall_challenge/outputs/uniprot_data_collection_report.md")
    
    # Create output directories
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Read RT names
    print("Reading RT sequences...")
    rt_names = []
    with open(input_csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rt_names.append(row['rt_name'])
    
    print(f"Found {len(rt_names)} RT sequences")
    
    # Collect annotations
    all_annotations = []
    successful = 0
    failed = []
    
    for i, rt_name in enumerate(rt_names, 1):
        print(f"\n[{i}/{len(rt_names)}] Processing {rt_name}...")
        
        # Search UniProt
        results = search_uniprot(rt_name)
        
        if results:
            # Take the best match (first result)
            best_match = results[0]
            annotation = extract_annotation(best_match)
            annotation["rt_name"] = rt_name
            all_annotations.append(annotation)
            successful += 1
            print(f"  ✓ Found: {annotation['uniprot_id']} - {annotation['protein_name']}")
        else:
            # No results found
            all_annotations.append({
                "rt_name": rt_name,
                "uniprot_id": "",
                "protein_name": "",
                "organism": "",
                "sequence_length": 0,
                "rt_domain": "",
                "rnase_h_domain": "",
                "active_sites": "",
                "catalytic_residues": "",
                "temperature_annotations": "",
                "ph_annotations": "",
                "function_description": "",
                "kinetic_parameters": ""
            })
            failed.append(rt_name)
            print(f"  ✗ No UniProt entry found")
    
    # Write CSV
    print(f"\nWriting results to {output_csv}...")
    fieldnames = [
        "rt_name", "uniprot_id", "protein_name", "organism", "sequence_length",
        "rt_domain", "rnase_h_domain", "active_sites", "catalytic_residues",
        "temperature_annotations", "ph_annotations", "function_description",
        "kinetic_parameters"
    ]
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_annotations)
    
    # Generate report
    print(f"Generating report at {report_path}...")
    
    # Calculate statistics
    stats = {
        "total": len(rt_names),
        "successful": successful,
        "failed": len(failed),
        "with_domains": sum(1 for a in all_annotations if a["rt_domain"]),
        "with_rnase_h": sum(1 for a in all_annotations if a["rnase_h_domain"]),
        "with_active_sites": sum(1 for a in all_annotations if a["active_sites"]),
        "with_function": sum(1 for a in all_annotations if a["function_description"]),
        "with_kinetics": sum(1 for a in all_annotations if a["kinetic_parameters"]),
        "with_temp": sum(1 for a in all_annotations if a["temperature_annotations"]),
        "with_ph": sum(1 for a in all_annotations if a["ph_annotations"])
    }
    
    # Write report
    with open(report_path, 'w') as f:
        f.write("# UniProt Data Collection Report\n\n")
        f.write(f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Summary\n\n")
        f.write(f"- **Total RTs processed**: {stats['total']}\n")
        f.write(f"- **Successfully found in UniProt**: {stats['successful']} ({stats['successful']/stats['total']*100:.1f}%)\n")
        f.write(f"- **Not found**: {stats['failed']} ({stats['failed']/stats['total']*100:.1f}%)\n\n")
        
        f.write("## Data Completeness\n\n")
        f.write(f"- **RT domain annotations**: {stats['with_domains']} ({stats['with_domains']/stats['total']*100:.1f}%)\n")
        f.write(f"- **RNase H domain annotations**: {stats['with_rnase_h']} ({stats['with_rnase_h']/stats['total']*100:.1f}%)\n")
        f.write(f"- **Active site residues**: {stats['with_active_sites']} ({stats['with_active_sites']/stats['total']*100:.1f}%)\n")
        f.write(f"- **Function descriptions**: {stats['with_function']} ({stats['with_function']/stats['total']*100:.1f}%)\n")
        f.write(f"- **Kinetic parameters**: {stats['with_kinetics']} ({stats['with_kinetics']/stats['total']*100:.1f}%)\n")
        f.write(f"- **Temperature annotations**: {stats['with_temp']} ({stats['with_temp']/stats['total']*100:.1f}%)\n")
        f.write(f"- **pH annotations**: {stats['with_ph']} ({stats['with_ph']/stats['total']*100:.1f}%)\n\n")
        
        if failed:
            f.write("## RTs Not Found in UniProt\n\n")
            for rt in failed:
                f.write(f"- {rt}\n")
            f.write("\n")
        
        f.write("## Key Findings\n\n")
        
        # Find RTs with most complete data
        complete_data = []
        for a in all_annotations:
            if a["uniprot_id"]:
                completeness = sum([
                    bool(a["rt_domain"]),
                    bool(a["rnase_h_domain"]),
                    bool(a["active_sites"]),
                    bool(a["function_description"]),
                    bool(a["kinetic_parameters"]),
                    bool(a["temperature_annotations"]),
                    bool(a["ph_annotations"])
                ])
                if completeness >= 3:
                    complete_data.append((a["rt_name"], a["uniprot_id"], completeness))
        
        if complete_data:
            complete_data.sort(key=lambda x: x[2], reverse=True)
            f.write("### RTs with Most Complete Biochemical Data\n\n")
            for rt_name, uniprot_id, score in complete_data[:10]:
                f.write(f"- **{rt_name}** ({uniprot_id}): {score}/7 data fields\n")
            f.write("\n")
        
        # Group by RT family
        f.write("### Success Rate by RT Family\n\n")
        family_stats = {}
        with open(input_csv, 'r') as csv_f:
            reader = csv.DictReader(csv_f)
            for row in reader:
                family = row['rt_family']
                if family not in family_stats:
                    family_stats[family] = {"total": 0, "found": 0}
                family_stats[family]["total"] += 1
                
                # Check if found
                for a in all_annotations:
                    if a["rt_name"] == row["rt_name"] and a["uniprot_id"]:
                        family_stats[family]["found"] += 1
                        break
        
        for family, counts in sorted(family_stats.items()):
            rate = counts["found"] / counts["total"] * 100 if counts["total"] > 0 else 0
            f.write(f"- **{family}**: {counts['found']}/{counts['total']} ({rate:.1f}%)\n")
        
        f.write("\n## Recommendations\n\n")
        f.write("1. For RTs not found in UniProt, consider manual literature search or direct sequence submission\n")
        f.write("2. Many entries lack detailed biochemical parameters - may need experimental characterization\n")
        f.write("3. Domain annotations are relatively complete but active site data is sparse\n")
        f.write("4. Temperature and pH optima are rarely documented in UniProt\n")
    
    print("\n" + "="*60)
    print("COLLECTION COMPLETE")
    print("="*60)
    print(f"Successfully found: {successful}/{len(rt_names)} RTs")
    print(f"Output CSV: {output_csv}")
    print(f"Report: {report_path}")

if __name__ == "__main__":
    main()
