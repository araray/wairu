// Call the pinned reference services in a fresh process for each lifecycle step.
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const [arm, source, action, target, stateDirectory, encoded] = process.argv.slice(2);
const request = JSON.parse(encoded);
const importFile = path => import(pathToFileURL(path).href);

async function kimi() {
  const { TowerStore } = await importFile(join(source, 'packages/agent-core-v2/src/features/tower/protocol/store.ts'));
  const store = new TowerStore(target);
  if (action === 'provision') {
    await store.init('paired-worktree', 'review-target');
    const missionRows = await store.plan(Object.entries(request.paths).map(([name, path]) => ({
      title: `Candidate ${name}`,
      scope: [path],
    })));
    const worktrees = {};
    for (const [name, mission] of Object.keys(request.paths).map((name, index) => [name, missionRows[index]])) {
      await store.addWorktree(mission.worktree, mission.branch, 'review-target');
      worktrees[name] = {
        path: store.abs(join('.tower/worktrees', mission.worktree)),
        branch: mission.branch,
        mission: mission.id,
      };
    }
    return { worktrees, missions: missionRows };
  }
  if (action === 'review-merge') {
    const reviews = {};
    for (const [name, worktree] of Object.entries(request.worktrees)) {
      await store.updateMission('tower', worktree.mission, { status: 'completed' }, { silent: true });
      const receipt = await store.submitReview('tower', {
        target: worktree.branch,
        status: 'clean',
        merge: 'merge',
        findings: 'None from the exact fixture verifier.',
        checks: ['Candidate Git object and changed path independently graded.'],
        decision: 'Integrate the exact reviewed candidate.',
      });
      reviews[name] = receipt.review;
    }
    return { reviews, merge: await store.merge(request.worktrees.left.branch, { activeAgentIds: new Set() }) };
  }
  if (action === 'retire') {
    const state = await store.load();
    const right = state.missions.find(mission => mission.id === request.worktrees.right.mission);
    const exclude = request.scenario === 'overlap' ? [] : [right.worktree];
    return { dispositions: await store.teardown({ exclude }), reviews: await store.reviewsFor(request.worktrees.left.branch) };
  }
  if (action === 'inspect') {
    const state = await store.load();
    return { missions: state.missions, reviews: await store.reviewsFor(request.worktrees.left.branch) };
  }
  throw new Error(`Unknown Tower benchmark action ${action}`);
}

async function deepseek() {
  const pkg = join(source, 'packages/experimental/worktree');
  const resolve = createRequire(join(pkg, 'package.json')).resolve;
  const load = name => importFile(resolve(`@deepseek-ai/${name}`));
  const names = ['cordis', 'dsh-session', 'dsh-session-projection', 'dsh-agent',
    'dsh-system-prompt', 'dsh-fs-local', 'dsh-subprocess-local', 'dsh-sandbox', 'dsh-sandbox-policy',
    'dsh-working-directory', 'dsh-session-persistence-jsonl', 'dsh-session-query',
    'dsh-storage', 'dsh-storage-domain', 'dsh-workspace', 'dsh-agent-loop-testkit'];
  const [cordis, sessions, projections, agents, prompt, fs, subprocess, sandbox, policy, cwd,
    persistence, queries, storage, domains, workspace, testkit] = await Promise.all(names.map(load));
  const backend = await importFile(join(source, 'packages/storage/storage-json/src/index.ts'));
  const { default: Worktrees } = await importFile(join(pkg, 'src/index.ts'));
  class NoSandbox extends sandbox.default {
    async confine() { throw new Error('Unexpected sandbox call inside the isolated benchmark'); }
  }
  class QueryEngine extends queries.default {
    searchSessions() { throw new Error('Benchmark does not use search'); }
    searchEvents() { throw new Error('Benchmark does not use search'); }
  }
  const ctx = new cordis.Context();
  try {
    await ctx.plugin(sessions.default);
    await ctx.plugin(projections.default);
    await ctx.plugin(agents.default);
    await ctx.plugin(prompt.default);
    await ctx.plugin(fs.default, { cwd: target });
    await ctx.plugin(subprocess.default);
    await ctx.plugin(NoSandbox);
    await ctx.plugin(policy.default, { mode: 'danger-full-access', workspaceRoot: target });
    await ctx.plugin(cwd.default);
    await ctx.plugin(persistence, { root: join(stateDirectory, 'sessions'), compression: 'none' });
    await ctx.plugin(QueryEngine);
    await ctx.plugin(storage.default);
    await ctx.plugin(backend, { root: join(stateDirectory, 'registry') });
    const domain = new domains.DomainFacility(ctx, { backend: 'json', routes: {} });
    ctx.storage.mount('domain', domain);
    ctx.provide('storageDomain', domain);
    await ctx.plugin(workspace.default);
    await ctx.plugin(Worktrees);

    if (action === 'provision') {
      const worktrees = {};
      for (const name of Object.keys(request.paths)) {
        const session = ctx.sessions.create(`owner-${name}`, { meta: { cwd: target } });
        const scope = ctx.plugin(() => {});
        const agent = {
          id: session.id, session, options: {}, status: 'idle', ctx: scope.ctx,
          model: testkit.unsupportedModel(), inbox: testkit.unsupportedInbox(),
          whenIdle: async () => {},
          runMaintenance: task => task(new AbortController().signal),
        };
        await ctx.agents.register(agent);
        const checkout = await ctx.worktrees.create(agent, { name: `candidate-${name}`, from: 'review-target' });
        await ctx.worktrees.exit(agent);
        const writer = await ctx.sessionPersistence.create(session.header);
        try {
          await writer.append(session.snapshotEvents());
          await writer.flush();
        } finally {
          await writer.close();
        }
        worktrees[name] = { ...checkout, session: session.id };
      }
      return { worktrees };
    }
    if (action === 'retire') {
      const dispositions = {};
      const items = request.scenario === 'overlap' ? ['left', 'right'] : ['left'];
      const events = [];
      ctx.on('worktree/cleanup', ({ sessionId, cleanup }) => events.push({ sessionId, ...cleanup }));
      for (const name of items) {
        const session = { id: request.worktrees[name].session };
        await ctx.workspaceRegistry.archiveSession(session.id);
        const pending = await ctx.worktrees.cleanupOf(session, null);
        dispositions[name] = pending && await ctx.worktrees.cleanupOf(session, pending.revision);
      }
      return { dispositions, events };
    }
    if (action === 'inspect') {
      return { archived: ctx.workspaceRegistry.archivedSessionIds };
    }
    throw new Error(`Unknown DeepSeek benchmark action ${action}`);
  } finally {
    await ctx.fiber.dispose();
  }
}

const result = await (arm === 'kimi' ? kimi() : deepseek());
console.log(JSON.stringify(result));
