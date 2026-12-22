import { AlertTriangle, CheckCircle2, Clock, RotateCcw } from "lucide-react";

import { SeriesLineChart, seriesChartAriaLabel } from "@/components/Charts";
import { InfoTip } from "@/components/InfoTip";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { formatRunDuration } from "@/lib/format";
import {
  isDefaultShowcaseValue,
  type ShowcaseParamState,
  type ShowcaseParamValue,
  type ShowcaseResult,
} from "@/lib/showcase";

/** Radix Select forbids an empty item value; the empty string round-trips as this. */
const EMPTY_OPTION = "__empty__";

function encodeOption(value: string): string {
  return value === "" ? EMPTY_OPTION : value;
}

function decodeOption(value: string): string {
  return value === EMPTY_OPTION ? "" : value;
}

function displayValue(value: ShowcaseParamValue): string {
  if (typeof value === "number" && Number.isNaN(value)) {
    return "";
  }
  return String(value);
}

/** One typed input control for a showcase parameter. */
function ParamControl({
  resultName,
  state,
  onChange,
}: {
  resultName: string;
  state: ShowcaseParamState;
  onChange?: (key: string, value: ShowcaseParamValue) => void;
}) {
  const { spec, value } = state;
  const id = `${resultName}-${spec.key}`;
  return (
    <div className="min-w-0 space-y-1">
      <Label htmlFor={id} className="text-xs">
        {spec.label}
      </Label>
      {spec.kind === "number" ? (
        <Input
          id={id}
          type="number"
          className="h-8"
          min={spec.min}
          max={spec.max}
          step={spec.step}
          value={displayValue(value)}
          onChange={(event) => onChange?.(spec.key, event.target.value)}
        />
      ) : spec.kind === "boolean" ? (
        <Button
          id={id}
          type="button"
          size="sm"
          variant={value === true ? "default" : "outline"}
          aria-pressed={value === true}
          onClick={() => onChange?.(spec.key, value !== true)}
        >
          {value === true ? "On" : "Off"}
        </Button>
      ) : spec.kind === "select" ? (
        <Select
          value={encodeOption(String(value))}
          onValueChange={(next) => onChange?.(spec.key, decodeOption(next))}
        >
          <SelectTrigger id={id} className="h-8">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {(spec.options ?? []).map((option) => (
              <SelectItem key={encodeOption(option)} value={encodeOption(option)}>
                {option === "" ? "(empty)" : option}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      ) : (
        <Input
          id={id}
          className="h-8"
          value={displayValue(value)}
          onChange={(event) => onChange?.(spec.key, event.target.value)}
        />
      )}
      {spec.help ? (
        <p className="text-xs text-muted-foreground">{spec.help}</p>
      ) : null}
    </div>
  );
}

/** One live function-showcase card: name, family, result, timing, inputs, chart/table. */
export function ShowcaseCard({
  result,
  onParamChange,
  onParamReset,
}: {
  result: ShowcaseResult;
  /** Called with the parameter key and its new value; the page re-runs the function. */
  onParamChange?: (key: string, value: ShowcaseParamValue) => void;
  /** Restore every input of this function to its default. */
  onParamReset?: () => void;
}) {
  const ok = result.status === "ok";
  const changed = result.params.filter(
    ({ spec, value }) => !isDefaultShowcaseValue(spec, value),
  ).length;
  return (
    <Card className="flex flex-col">
      <CardHeader className="space-y-2 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <CardTitle className="font-mono text-sm">{result.name}</CardTitle>
          <Badge variant="secondary">{result.family}</Badge>
          <InfoTip controlId="showcase-inputs" />
          {ok ? (
            <Badge variant="outline" className="gap-1">
              <CheckCircle2 className="h-3 w-3" aria-hidden /> ran
            </Badge>
          ) : (
            <Badge variant="destructive" className="gap-1">
              <AlertTriangle className="h-3 w-3" aria-hidden />
              {result.code ?? "error"}
            </Badge>
          )}
          <Badge
            variant="outline"
            className="gap-1 font-mono"
            title="Wall-clock time measured around this function's runner in this browser"
          >
            <Clock className="h-3 w-3" aria-hidden />
            {formatRunDuration(result.durationMs)}
          </Badge>
        </div>
        <CardDescription>{result.blurb}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="break-words text-sm">{result.summary}</p>
        {result.params.length > 0 ? (
          <details
            className="rounded-md border p-3"
            open={changed > 0}
          >
            <summary className="cursor-pointer select-none text-sm font-medium">
              Inputs ({result.params.length})
              {changed > 0 ? ` — ${changed} changed` : " — defaults"}
            </summary>
            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              {result.params.map((state) => (
                <ParamControl
                  key={state.spec.key}
                  resultName={result.name}
                  state={state}
                  onChange={onParamChange}
                />
              ))}
            </div>
            {changed > 0 && onParamReset ? (
              <Button
                type="button"
                variant="outline"
                size="sm"
                className="mt-3"
                onClick={onParamReset}
              >
                <RotateCcw className="h-3 w-3" aria-hidden />
                Reset inputs
              </Button>
            ) : null}
          </details>
        ) : null}
        {result.details ? (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Output</TableHead>
                <TableHead className="text-right">Value</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {result.details.map((detail) => (
                <TableRow key={detail.label}>
                  <TableCell>{detail.label}</TableCell>
                  <TableCell className="text-right font-mono">
                    {detail.value}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : null}
        {result.series && result.series.length > 0 ? (
          <SeriesLineChart
            seriesList={result.series}
            ariaLabel={seriesChartAriaLabel(result.series)}
          />
        ) : null}
        {result.table ? (
          <Table>
            <TableHeader>
              <TableRow>
                {result.table.head.map((head) => (
                  <TableHead key={head}>{head}</TableHead>
                ))}
              </TableRow>
            </TableHeader>
            <TableBody>
              {result.table.rows.map((row, i) => (
                <TableRow key={i}>
                  {row.map((cell, j) => (
                    <TableCell key={j} className={j > 0 ? "font-mono" : undefined}>
                      {cell}
                    </TableCell>
                  ))}
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : null}
      </CardContent>
    </Card>
  );
}
