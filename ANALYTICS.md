# How is GPU tester doing?

Ask your agent:

> How is GPU tester doing?

The site sends PostHog two events, only from `gpu-tester.pages.dev`: `$pageview`, and `link_opened` with a short name in `link`. Test results are never sent.

To stop counting a browser, open [/?me](https://gpu-tester.pages.dev/?me) in it once. [/?me=off](https://gpu-tester.pages.dev/?me=off) counts it again.

## For the agent

Run these with the `posthog` MCP server's `execute-sql` tool, in project `548763`. They are read-only. The project is shared by several sites, so always keep the `$host` filter.

Visitors and page views:

```sql
SELECT
    uniq(person_id) AS visitors,
    count() AS pageviews
FROM events
WHERE event = '$pageview'
  AND properties.$host = 'gpu-tester.pages.dev'
  AND NOT properties.$virt_is_bot
  AND timestamp >= now() - INTERVAL 30 DAY
```

Top 5 links:

```sql
SELECT
    properties.link AS link,
    count() AS opens
FROM events
WHERE event = 'link_opened'
  AND properties.$host = 'gpu-tester.pages.dev'
  AND NOT properties.$virt_is_bot
  AND timestamp >= now() - INTERVAL 30 DAY
GROUP BY link
ORDER BY opens DESC
LIMIT 5
```

Answer in this form, then stop. Add days, countries or referrers only if asked.

> **Last 30 days:** X visitors, Y page views.
> **Top links:** github A, tushar B, bytedance paper C

Good to know:

- Each browser counts as one visitor. Browsers where the owner opened `/?me` are not counted from then on.
- Browsers that block PostHog are not counted, so real numbers are higher.
- If a query fails, say so. Do not report it as zero.
