import type { ReactNode } from "react";
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight } from "lucide-react";
import { Button } from "./Button";

export interface TableColumn<T> {
  id: string;
  header: string;
  sortable?: boolean;
  isRowHeader?: boolean;
  render: (row: T) => ReactNode;
  className?: string;
}

export interface TableProps<T> {
  caption: string;
  columns: TableColumn<T>[];
  rows: T[];
  rowKey: (row: T) => string;
  sortBy?: string;
  sortDir?: "asc" | "desc";
  onSort?: (columnId: string) => void;
  onRowClick?: (row: T) => void;
  loading?: boolean;
  empty?: ReactNode;
  page?: number;
  pageSize?: number;
  total?: number;
  onPageChange?: (nextPage: number) => void;
  toolbar?: ReactNode;
}

export function Table<T>({
  caption,
  columns,
  rows,
  rowKey,
  sortBy,
  sortDir,
  onSort,
  onRowClick,
  loading = false,
  empty,
  page,
  pageSize,
  total,
  onPageChange,
  toolbar,
}: TableProps<T>) {
  const totalPages =
    total !== undefined && pageSize && pageSize > 0
      ? Math.max(1, Math.ceil(total / pageSize))
      : 1;

  return (
    <div className="vl-panel overflow-hidden">
      {toolbar && (
        <div
          className="flex flex-wrap items-center gap-3 px-4 py-3"
          style={{ borderBlockEnd: "1px solid var(--border)" }}
        >
          {toolbar}
        </div>
      )}

      <div className="vl-table-wrap" tabIndex={0} role="region" aria-label={caption}>
        <table className="vl-table">
          <caption className="visually-hidden">{caption}</caption>
          <thead>
            <tr>
              {columns.map((col) => {
                const isSorted = sortBy === col.id;
                const ariaSort = col.sortable
                  ? isSorted
                    ? sortDir === "asc"
                      ? "ascending"
                      : "descending"
                    : "none"
                  : undefined;
                return (
                  <th key={col.id} scope="col" aria-sort={ariaSort} className={col.className}>
                    {col.sortable && onSort ? (
                      <button
                        type="button"
                        onClick={() => onSort(col.id)}
                        className="inline-flex items-center gap-1.5 border-0 bg-transparent p-0 font-medium text-inherit cursor-pointer"
                      >
                        <span>{col.header}</span>
                        {isSorted ? (
                          sortDir === "asc" ? (
                            <ArrowUp size={13} aria-hidden="true" />
                          ) : (
                            <ArrowDown size={13} aria-hidden="true" />
                          )
                        ) : (
                          <ArrowUpDown size={13} aria-hidden="true" />
                        )}
                      </button>
                    ) : (
                      col.header
                    )}
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {loading ? (
              <tr>
                <td colSpan={columns.length} className="py-10 text-center vl-muted">
                  Loading records…
                </td>
              </tr>
            ) : rows.length === 0 ? (
              <tr>
                <td colSpan={columns.length} className="p-0">
                  {empty || (
                    <div className="py-10 text-center vl-muted">No matching records found.</div>
                  )}
                </td>
              </tr>
            ) : (
              rows.map((row) => (
                <tr
                  key={rowKey(row)}
                  data-clickable={onRowClick ? "true" : undefined}
                  tabIndex={onRowClick ? 0 : undefined}
                  onClick={onRowClick ? () => onRowClick(row) : undefined}
                  onKeyDown={
                    onRowClick
                      ? (e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            const tag = (e.target as HTMLElement).tagName;
                            if (tag === "BUTTON" || tag === "A" || tag === "INPUT") return;
                            e.preventDefault();
                            onRowClick(row);
                          }
                        }
                      : undefined
                  }
                >
                  {columns.map((col) =>
                    col.isRowHeader ? (
                      <th key={col.id} scope="row" className={`font-normal ${col.className ?? ""}`}>
                        {col.render(row)}
                      </th>
                    ) : (
                      <td key={col.id} data-label={col.header} className={col.className}>
                        {col.render(row)}
                      </td>
                    )
                  )}
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      {onPageChange && page !== undefined && total !== undefined && pageSize !== undefined && total > pageSize && (
        <div
          className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 text-[13px] vl-muted"
          style={{ borderBlockStart: "1px solid var(--border)" }}
        >
          <span className="vl-tabular">
            Page {page} of {totalPages} ({total.toLocaleString()} total)
          </span>
          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={page <= 1}
              onClick={() => onPageChange(page - 1)}
            >
              <ChevronLeft size={14} aria-hidden="true" />
              Previous
            </Button>
            <Button
              variant="secondary"
              size="sm"
              disabled={page >= totalPages}
              onClick={() => onPageChange(page + 1)}
            >
              Next
              <ChevronRight size={14} aria-hidden="true" />
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
