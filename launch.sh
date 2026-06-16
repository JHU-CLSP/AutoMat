#!/bin/bash
# AutoMat launcher script

set -e

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default values
CLAIM_PATH=""
AGENT="automat"
AGENT_MODE="orchestrated"
MAX_RECOVERY_ROUNDS="0"
VERBOSE=false
ARCHIVE=false
OUTPUT=""
PROVIDER=""
API_KEY=""
BASE_URL=""
MODEL_PRESET=""
USE_KIMI=false

# Function to print colored output
print_color() {
    echo -e "${2}${1}${NC}"
}

# Function to show usage
show_usage() {
    cat << EOF
Usage: $0 [OPTIONS]

AutoMat Reproducibility Benchmark Launcher

Options:
    -c, --claim PATH        Path to claim directory (required)
    -a, --agent AGENT       Agent to use (default: automat)
                           Options: automat, automat:<conda_env>,
                                    cc, cc:<conda_env>, codex, codex:<conda_env>
    --agent-mode MODE       AutoMat agent mode: orchestrated, hybrid
                           (default: orchestrated)
    --max-recovery-rounds N Global recovery rounds for orchestrated/hybrid modes
                           (default: 0; hybrid with 0 implies 1)
    -v, --verbose          Enable verbose output
    -A, --archive          Archive run results
    -o, --output FILE      Output results to JSON file
    -p, --provider NAME    LLM provider: anthropic, openai, gemini (default: \$LLM_PROVIDER or anthropic)
    --opus                 Use the claude-opus-4-6 model
    --sonnet               Use the claude-sonnet-4-6 model
    --kimi                 Use Kimi as an Anthropic-compatible backend for Claude Code
    --api-key KEY          API key for the LLM provider (overrides env var)
    --base-url URL         Base URL for the LLM provider (overrides env var)
    -h, --help             Show this help message

Environment Variables:
    LLM_PROVIDER           Default LLM provider (anthropic, openai, gemini)
    ANTHROPIC_API_KEY      API key for Anthropic Claude
    ANTHROPIC_BASE_URL     Base URL for Anthropic API
    OPENAI_API_KEY         API key for OpenAI
    OPENAI_BASE_URL        Base URL for OpenAI API
    GOOGLE_API_KEY         API key for Google Gemini
    KIMI_API_KEY           API key for Kimi
    KIMI_BASE_URL          Base URL for Kimi

Examples:
    # Run with AutoMat agent (Claude SDK; default agent)
    $0 -c claims/AUTOMAT-0001 -a automat -A

    # Run with specific provider
    $0 -c claims/AUTOMAT-0001 -a automat -p openai --api-key sk-...

    # Run with AutoMat agent using specific conda environment
    $0 -c claims/AUTOMAT-0001 -a automat:matsci_env

    # Run with Claude Code CLI agent
    $0 -c claims/AUTOMAT-0001 -a cc -A

    # Run Claude Code against Kimi's Anthropic-compatible backend
    $0 -c claims/AUTOMAT-0001 -a cc --kimi --sonnet

    # Run with Claude Code agent using specific conda environment
    $0 -c claims/AUTOMAT-0001 -a cc:matsci_env

    # Run with OpenAI Codex CLI agent
    $0 -c claims/AUTOMAT-0001 -a codex -p openai

    # Run with Codex CLI agent using specific conda environment
    $0 -c claims/AUTOMAT-0001 -a codex:matsci_env -p openai

EOF
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--claim)
            CLAIM_PATH="$2"
            shift 2
            ;;
        -a|--agent)
            AGENT="$2"
            shift 2
            ;;
        --agent-mode)
            AGENT_MODE="$2"
            shift 2
            ;;
        --max-recovery-rounds)
            MAX_RECOVERY_ROUNDS="$2"
            shift 2
            ;;
        -v|--verbose)
            VERBOSE=true
            shift
            ;;
        -A|--archive)
            ARCHIVE=true
            shift
            ;;
        -o|--output)
            OUTPUT="$2"
            shift 2
            ;;
        -p|--provider)
            PROVIDER="$2"
            shift 2
            ;;
        --opus)
            if [ -n "$MODEL_PRESET" ]; then
                print_color "Error: --opus and --sonnet are mutually exclusive" "$RED"
                exit 1
            fi
            MODEL_PRESET="opus"
            shift
            ;;
        --sonnet)
            if [ -n "$MODEL_PRESET" ]; then
                print_color "Error: --opus and --sonnet are mutually exclusive" "$RED"
                exit 1
            fi
            MODEL_PRESET="sonnet"
            shift
            ;;
        --kimi)
            USE_KIMI=true
            shift
            ;;
        --api-key)
            API_KEY="$2"
            shift 2
            ;;
        --base-url)
            BASE_URL="$2"
            shift 2
            ;;
        -h|--help)
            show_usage
            exit 0
            ;;
        *)
            print_color "Unknown option: $1" "$RED"
            show_usage
            exit 1
            ;;
    esac
done

# Validate required arguments
if [ -z "$CLAIM_PATH" ]; then
    print_color "Error: Claim path is required" "$RED"
    show_usage
    exit 1
fi

# Check if claim directory exists
if [ ! -d "$CLAIM_PATH" ]; then
    print_color "Error: Claim directory not found: $CLAIM_PATH" "$RED"
    exit 1
fi

AGENT_NAME="${AGENT%%:*}"
if [ "$USE_KIMI" = true ] && [ "$AGENT_NAME" != "cc" ]; then
    print_color "Error: --kimi is only supported with -a cc or -a cc:<conda_env>" "$RED"
    exit 1
fi
if [ "$USE_KIMI" = true ] && [ -n "$PROVIDER" ] && [ "$PROVIDER" != "anthropic" ]; then
    print_color "Error: --kimi cannot be combined with --provider values other than anthropic" "$RED"
    exit 1
fi

# Print configuration
print_color "\n=== AutoMat Launcher ===" "$GREEN"
echo "Claim: $CLAIM_PATH"
echo "Agent: $AGENT"
echo "Agent Mode: $AGENT_MODE"
echo "Max Recovery Rounds: $MAX_RECOVERY_ROUNDS"

if [ "$VERBOSE" = true ]; then
    echo "Verbose: Enabled"
fi

if [ "$ARCHIVE" = true ]; then
    echo "Archive: Enabled"
fi

if [ -n "$OUTPUT" ]; then
    echo "Output: $OUTPUT"
fi

if [ -n "$MODEL_PRESET" ]; then
    case "$MODEL_PRESET" in
        opus)
            echo "Model Override: claude-opus-4-6"
            ;;
        sonnet)
            echo "Model Override: claude-sonnet-4-6"
            ;;
    esac
fi

if [ "$USE_KIMI" = true ]; then
    echo "Backend Preset: kimi"
fi

if [ -n "$PROVIDER" ]; then
    echo "Provider: $PROVIDER"
fi

print_color "======================================\n" "$GREEN"

# Build Python command
PYTHON_CMD=(
    python3 automat.py
    --claim-path "$CLAIM_PATH"
    --agent "$AGENT"
    --agent-mode "$AGENT_MODE"
    --max-recovery-rounds "$MAX_RECOVERY_ROUNDS"
)

if [ "$VERBOSE" = true ]; then
    PYTHON_CMD+=(--verbose)
fi

if [ "$ARCHIVE" = true ]; then
    PYTHON_CMD+=(--archive)
fi

if [ -n "$OUTPUT" ]; then
    PYTHON_CMD+=(--output "$OUTPUT")
fi

case "$MODEL_PRESET" in
    opus)
        PYTHON_CMD+=(--opus)
        ;;
    sonnet)
        PYTHON_CMD+=(--sonnet)
        ;;
    "")
        ;;
esac

if [ "$USE_KIMI" = true ]; then
    PYTHON_CMD+=(--kimi)
fi

if [ -n "$PROVIDER" ]; then
    PYTHON_CMD+=(--provider "$PROVIDER")
fi

if [ -n "$API_KEY" ]; then
    PYTHON_CMD+=(--api-key "$API_KEY")
fi

if [ -n "$BASE_URL" ]; then
    PYTHON_CMD+=(--base-url "$BASE_URL")
fi

# Execute the harness
print_color "Starting AutoMat harness..." "$GREEN"

if [ "$VERBOSE" = true ]; then
    printf 'Command:'
    printf ' %q' "${PYTHON_CMD[@]}"
    printf '\n'
fi

"${PYTHON_CMD[@]}"

# Check exit code
if [ $? -eq 0 ]; then
    print_color "\n✓ Reproduction completed successfully" "$GREEN"
else
    print_color "\n✗ Reproduction failed" "$RED"
    exit 1
fi
