import { AlertTriangle, CheckCircle2 } from "lucide-react";

import { SeriesLineChart } from "@/components/Charts";
import { Badge } from "@/components/ui/badge";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import type { ShowcaseResult } from "@/lib/showcase";

/** One live function-showcase card: name, family, result, chart/table. */
export function ShowcaseCard({ result }: { result: ShowcaseResult }) {
  const ok = result.status === "ok";
  return (
    <Card className="flex flex-col">
      <CardHeader className="space-y-2 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <CardTitle className="font-mono text-sm">{result.name}</CardTitle>
          <Badge variant="secondary">{result.family}</Badge>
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
        </div>
        <CardDescription>{result.blurb}</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <p className="break-words text-sm">{result.summary}</p>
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
          <SeriesLineChart seriesList={result.series} />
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
