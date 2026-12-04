/*
Copyright 2024 The Aibrix Team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package syncprefixcacheindexer

import "testing"

var extraKeysTestBlock = []byte{0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4}

func storeOneBlock(t *testing.T, table *SyncPrefixHashTable, pod string, hash int64, loraName string, extra [][]interface{}) {
	t.Helper()
	err := table.ProcessBlockStored(BlockStored{
		BlockHashes: []int64{hash},
		Tokens:      [][]byte{extraKeysTestBlock},
		ModelName:   "m",
		LoraID:      -1,
		LoraName:    loraName,
		GroupIdx:    -1,
		SourcePod:   pod,
		ExtraKeys:   extra,
	})
	if err != nil {
		t.Fatalf("ProcessBlockStored: %v", err)
	}
}

// vLLM folds a block's multimodal items and the request's cache_salt into its
// hash. A request with another image (or another salt) renders to the same
// tokens, which is all the gateway hashes, but cannot reuse that block.
func TestExtraKeysBlocksDoNotMatchByTokensAlone(t *testing.T) {
	for _, tc := range []struct {
		name      string
		extra     [][]interface{}
		wantMatch bool
	}{
		{name: "no extra keys", wantMatch: true},
		{name: "nil per block", extra: [][]interface{}{nil}, wantMatch: true},
		{name: "image item", extra: [][]interface{}{{[]interface{}{"img-sha-a", int64(0)}}}},
		{name: "cache salt", extra: [][]interface{}{{"tenant-a"}}},
		{name: "prompt embeds", extra: [][]interface{}{{[]byte{0xde, 0xad}}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			table := NewSyncPrefixHashTable()
			defer table.Close()
			storeOneBlock(t, table, "ns/pod-a", 101, "", tc.extra)

			matches, _ := table.MatchPrefix("m", -1, extraKeysTestBlock, map[string]struct{}{"ns/pod-a": {}})
			if got := matches["ns/pod-a"] > 0; got != tc.wantMatch {
				t.Fatalf("pod-a matched=%v (%v), want %v", got, matches, tc.wantMatch)
			}
		})
	}
}

// Two pods that cached the same placeholder tokens for two different images
// must keep separate entries, so removing one pod's block leaves the other's.
func TestExtraKeysKeepDifferentImagesApart(t *testing.T) {
	table := NewSyncPrefixHashTable()
	defer table.Close()
	storeOneBlock(t, table, "ns/pod-a", 101, "", [][]interface{}{{[]interface{}{"img-a", int64(0)}}})
	storeOneBlock(t, table, "ns/pod-b", 102, "", [][]interface{}{{[]interface{}{"img-b", int64(0)}}})

	value, ok := table.contextMap.Load(ModelContext{ModelName: "m", LoraID: -1})
	if !ok {
		t.Fatal("context not created")
	}
	ctx := value.(*ContextData)
	ha := ctx.hashMapping.engineToAibrix[101]
	hb := ctx.hashMapping.engineToAibrix[102]
	if ha == hb {
		t.Fatalf("blocks for different images share index entry %d", ha)
	}
}

// The adapter name is part of every adapter block's extra keys, but the index
// already keys adapter blocks by that name, so adapter requests still match.
func TestExtraKeysLoRANameStillMatchesAdapterRequests(t *testing.T) {
	table := NewSyncPrefixHashTable()
	defer table.Close()
	storeOneBlock(t, table, "ns/pod-a", 201, "adapter-1", [][]interface{}{{"adapter-1"}})

	matches, _ := table.MatchPrefix("m", LoraIDFromName("adapter-1"), extraKeysTestBlock, map[string]struct{}{"ns/pod-a": {}})
	if matches["ns/pod-a"] == 0 {
		t.Fatalf("adapter request did not match the adapter's block: %v", matches)
	}
}
