#pragma once

#include <cstdint>

namespace wse2opt {

struct MbMission;

bool InstallAgentRelationCacheHooks();
bool IsAgentRelationCacheInstalled();

// Pre-populates the entire L1 agent relation cache on the main thread so that
// concurrent worker threads calling mbMission::getAgentRelation are 100% read-only.
void PrepareAgentRelationCacheReadOnly(MbMission* mission);

// Monotonic epoch incremented on any agent spawn/death/team/relation/rider/scene mutation.
uint64_t GetAgentStateEpoch();
void BumpAgentStateEpoch();

// Fine-grained monotonic epoch incremented ONLY when team/agent relations change
// or scene-prop collision geometry/visibility mutates (never on ordinary agent deaths
// or non-mutating WSE2 script opcodes).
uint64_t GetRelationOrSceneEpoch();
void BumpRelationOrSceneEpoch();

} // namespace wse2opt
