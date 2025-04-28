#!/bin/bash

# Demo script for the AI Data Analyst CLI
# This demonstrates the full conversational flow with approval handling

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║   AI Data Analyst - Interactive Demo                           ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "This demo will showcase:"
echo "  1. ✅ Simple chat interaction"
echo "  2. 🔍 File analysis (interactive mode)"
echo "  3. 📋 Multi-step planning with approval"
echo ""
echo "Press Ctrl+C at any time to exit"
echo ""
read -p "Press Enter to start the demo..."

cd "$(dirname "$0")"
source backend/.venv/bin/activate

# Start the interactive CLI
python3 cli.py

echo ""
echo "Demo complete! Thank you for testing the AI Data Analyst."
