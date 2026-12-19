// Recharts graphs (the graph library), themed through the shadcn
// ChartContainer building block. Series always differ by dash pattern
// as well as colour, never by colour alone.
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  XAxis,
  YAxis,
} from "recharts";

import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import type { ChartSeries } from "@/lib/showcase";

/**
 * Dash pattern per series index: the primary series is solid and
 * every other series gets a distinct pattern, so multi-series
 * charts never differ by colour alone (observed vs rolling mean,
 * observed/trend/seasonal, original vs filled, trend vs seasonal).
 * Patterns past the end of the list are generated from the index
 * (`${2i} ${i}`), which is distinct from every listed pattern and
 * from every other generated one, so the guarantee has no cutoff.
 *
 * A *dashed primary* (index 0 with `dashed`) uses
 * `DASHED_PRIMARY_PATTERN` — deliberately NOT `SERIES_DASH_PATTERNS[0]`:
 * series index 1 maps to that listed pattern ("6 4"), so reusing it for
 * a dashed primary made series 0 and 1 collide (differing by colour
 * alone), breaking the guarantee above. The dashed-primary pattern is
 * distinct from every listed pattern and from every generated
 * `${2i} ${i}` pattern (which is a two-number pattern).
 */
const SERIES_DASH_PATTERNS: readonly string[] = ["6 4", "2 3", "12 3 3 3", "1 3"];
const DASHED_PRIMARY_PATTERN = "8 2 2 2";

/** `strokeDasharray` for the series at `index` (`dashed` forces one on the primary). */
export function strokeDasharrayForSeries(index: number, dashed?: boolean): string | undefined {
  if (index === 0 && !dashed) {
    return undefined;
  }
  if (index === 0) {
    return DASHED_PRIMARY_PATTERN;
  }
  return SERIES_DASH_PATTERNS[index - 1] ?? `${2 * index} ${index}`;
}

// Full hsl() colours: the --chart-* variables hold raw HSL components
// (shadcn convention), so a bare var(--chart-1) is not a valid colour.
const SERIES_COLORS = [
  "hsl(var(--chart-1))",
  "hsl(var(--chart-2))",
  "hsl(var(--chart-3))",
  "hsl(var(--chart-4))",
  "hsl(var(--chart-5))",
];

interface MergedRow {
  index: number;
  label: string;
  [key: string]: number | string;
}

function mergeSeries(seriesList: ChartSeries[]): MergedRow[] {
  const byIndex = new Map<number, MergedRow>();
  for (const chartSeries of seriesList) {
    for (const point of chartSeries.data) {
      let row = byIndex.get(point.index);
      if (!row) {
        row = { index: point.index, label: point.label };
        byIndex.set(point.index, row);
      }
      row[chartSeries.name] = point.value;
      if (!row.label && point.label) {
        row.label = point.label;
      }
    }
  }
  return [...byIndex.values()].sort((a, b) => a.index - b.index);
}

function configFor(seriesList: ChartSeries[]): ChartConfig {
  // Index-based keys: series names may contain spaces/parentheses, which
  // are not valid in the generated `--color-<key>` CSS variables.
  const config: ChartConfig = {};
  seriesList.forEach((chartSeries, i) => {
    config[`s${i}`] = {
      label: chartSeries.name,
      color: SERIES_COLORS[i % SERIES_COLORS.length],
    };
  });
  return config;
}

/**
 * Screen-reader description of a multi-series line chart: Recharts
 * renders an SVG with no text alternative, so the card supplies one
 * naming every series (colour is never the only distinction).
 */
export function seriesChartAriaLabel(seriesList: ChartSeries[]): string {
  if (seriesList.length === 0) {
    return "Empty line chart";
  }
  const names = seriesList.map((chartSeries) => chartSeries.name).join("; ");
  return `Line chart with ${seriesList.length} series: ${names}`;
}

/** Multi-series line chart from showcase/pipeline ChartSeries data. */
export function SeriesLineChart({
  seriesList,
  ariaLabel,
}: {
  seriesList: ChartSeries[];
  /** Screen-reader description of the chart (the SVG itself is not readable). */
  ariaLabel?: string;
}) {
  const rows = mergeSeries(seriesList);
  if (rows.length === 0) {
    return <p className="text-sm text-muted-foreground">No points to plot.</p>;
  }
  return (
    <ChartContainer
      config={configFor(seriesList)}
      className="aspect-auto h-[260px] w-full"
      role={ariaLabel ? "img" : undefined}
      aria-label={ariaLabel}
    >
      <LineChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
        <CartesianGrid vertical={false} />
        <XAxis
          dataKey="label"
          tickLine={false}
          axisLine={false}
          minTickGap={40}
        />
        <YAxis
          tickLine={false}
          axisLine={false}
          width={56}
          tickFormatter={(value: number) =>
            Math.abs(value) >= 10000
              ? value.toLocaleString("en-GB")
              : Number(value.toFixed(2)).toString()
          }
        />
        <ChartTooltip content={<ChartTooltipContent />} />
        {seriesList.length > 1 ? <Legend /> : null}
        {seriesList.map((chartSeries, i) => (
          <Line
            key={chartSeries.name}
            dataKey={chartSeries.name}
            type="monotone"
            stroke={`var(--color-s${i})`}
            strokeWidth={2}
            strokeDasharray={strokeDasharrayForSeries(i, chartSeries.dashed)}
            dot={false}
            connectNulls
          />
        ))}
      </LineChart>
    </ChartContainer>
  );
}

/** Single-series bar chart from labelled values (ACF/PACF, scores...). */
export function LabelledBarChart({
  name,
  labels,
  values,
}: {
  name: string;
  labels: string[];
  values: number[];
}) {
  const rows = labels.map((label, i) => ({ label, value: values[i] as number }));
  return (
    <ChartContainer
      config={{ value: { label: name, color: SERIES_COLORS[0] } }}
      className="aspect-auto h-[260px] w-full"
    >
      <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
        <CartesianGrid vertical={false} />
        <XAxis
          dataKey="label"
          tickLine={false}
          axisLine={false}
          minTickGap={8}
          interval="preserveStartEnd"
        />
        <YAxis
          tickLine={false}
          axisLine={false}
          width={56}
          tickFormatter={(value: number) =>
            Math.abs(value) >= 10000
              ? value.toLocaleString("en-GB")
              : Number(value.toFixed(2)).toString()
          }
        />
        <ChartTooltip content={<ChartTooltipContent />} />
        <Bar dataKey="value" name={name} fill="var(--color-value)" radius={2} />
      </BarChart>
    </ChartContainer>
  );
}
