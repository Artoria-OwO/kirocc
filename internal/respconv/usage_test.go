package respconv

import (
	"testing"

	"github.com/d-kuro/kirocc/internal/kiroproto"
)

// Kiro ends every turn with a metadataEvent that carries only stopReason, so
// its tokenUsage object decodes to zeros. Treating that event's arrival as
// "authoritative usage received" reported usage as 0/0 forever and made the
// tiktoken and contextUsage fallbacks dead code. These cases pin the chain.
func TestResolvedUsage_FallbackChain(t *testing.T) {
	tests := []struct {
		name       string
		setup      func(a *responseAccumulator)
		wantInput  int
		wantOutput int
	}{
		{
			name: "metadata with tokenUsage is authoritative",
			setup: func(a *responseAccumulator) {
				a.PreCountedInputTokens = 999
				a.ProcessEvent(kiroproto.Event{Type: "metadataEvent", InputTokens: 100, OutputTokens: 50})
			},
			wantInput:  100,
			wantOutput: 50,
		},
		{
			name: "metadata without tokenUsage falls back to tiktoken pre-count",
			setup: func(a *responseAccumulator) {
				a.PreCountedInputTokens = 1234
				a.ProcessEvent(kiroproto.Event{Type: "assistantResponseEvent", Content: "hello world"}) // 11 runes -> 2
				a.ProcessEvent(kiroproto.Event{Type: "metadataEvent"})
			},
			wantInput:  1234,
			wantOutput: 2,
		},
		{
			name: "metering supplies tokens when metadata carried none",
			setup: func(a *responseAccumulator) {
				a.PreCountedInputTokens = 999
				a.ProcessEvent(kiroproto.Event{Type: "metadataEvent"})
				a.ProcessEvent(kiroproto.Event{Type: "meteringEvent", InputTokens: 30, OutputTokens: 10})
			},
			wantInput:  30,
			wantOutput: 10,
		},
		{
			name: "metering does not override metadata that had tokens",
			setup: func(a *responseAccumulator) {
				a.ProcessEvent(kiroproto.Event{Type: "metadataEvent", InputTokens: 100, OutputTokens: 50})
				a.ProcessEvent(kiroproto.Event{Type: "meteringEvent", InputTokens: 999, OutputTokens: 999})
			},
			wantInput:  100,
			wantOutput: 50,
		},
		{
			name: "contextUsage estimate used when nothing else is available",
			setup: func(a *responseAccumulator) {
				a.ContextWindowSize = 200_000
				a.ProcessEvent(kiroproto.Event{Type: "assistantResponseEvent", Content: "abcd"}) // 4 runes -> 1
				a.ProcessEvent(kiroproto.Event{Type: "metadataEvent"})
				a.ProcessEvent(kiroproto.Event{Type: "contextUsageEvent", ContextUsagePercentage: 10})
			},
			wantInput:  19_999, // 10% of 200k, minus the estimated output
			wantOutput: 1,
		},
		{
			name: "no signal at all reports zero",
			setup: func(a *responseAccumulator) {
				a.ProcessEvent(kiroproto.Event{Type: "metadataEvent"})
			},
			wantInput:  0,
			wantOutput: 0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var acc responseAccumulator
			tt.setup(&acc)
			gotInput, gotOutput := acc.resolvedUsage()
			if gotInput != tt.wantInput || gotOutput != tt.wantOutput {
				t.Errorf("resolvedUsage() = (%d, %d), want (%d, %d)",
					gotInput, gotOutput, tt.wantInput, tt.wantOutput)
			}
		})
	}
}

// The end-to-end shape matters as much as the numbers: Claude Code's /context
// reads these exact keys, and a zero input_tokens leaves it with nothing to
// show for "used".
func TestUsageMap_ReportsNonZeroAfterFallback(t *testing.T) {
	var acc responseAccumulator
	acc.PreCountedInputTokens = 4321
	acc.ProcessEvent(kiroproto.Event{Type: "assistantResponseEvent", Content: "some visible answer"})
	acc.ProcessEvent(kiroproto.Event{Type: "metadataEvent"})

	in, out := acc.resolvedUsage()
	usage := acc.UsageMap(in, out)

	if usage["input_tokens"] == 0 {
		t.Errorf("input_tokens must not be 0 when a pre-count exists: %v", usage)
	}
	if usage["output_tokens"] == 0 {
		t.Errorf("output_tokens must not be 0 when visible text was produced: %v", usage)
	}
	for _, k := range []string{"input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"} {
		if _, ok := usage[k]; !ok {
			t.Errorf("usage missing key %q: %v", k, usage)
		}
	}
}
